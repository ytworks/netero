"""Compile the two supported eSCN architectures to the NETUMA01 tensor program."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SOURCE = "c08e91316ec1cf4ded774442c5518e7fa7635506"
SMALL = "uma-s-1p2p1"
MEDIUM = "uma-m-1p1"
COMMON = ("oc20", "odac", "omat", "omc", "omol")
TASKS = {MEDIUM: COMMON, SMALL: tuple(sorted((*COMMON, "oc22", "oc25")))}
OP_NAMES = ("const", "edge", "gemm", "add", "mul", "silu", "sigmoid", "slice",
            "cat", "ln", "rms", "gather", "scatter", "balance", "gate")


@dataclass(frozen=True)
class Shape:
    model: str
    degree: int
    layers: int
    channels: int
    experts: int
    basis: int
    task_heads: bool
    charge_channels: tuple = ()
    spin_channels: tuple = ()


SHAPES = {
    SMALL: Shape(SMALL, 2, 4, 128, 64, 32, True, (0, 1, 2)),
    MEDIUM: Shape(MEDIUM, 4, 10, 128, 32, 128, False),
}


@dataclass(frozen=True)
class System:
    z: tuple[int, ...]
    task: str
    charge: int
    spin: int

    def validate(self, model):
        if not self.z or any(type(z) is not int or not 1 <= z < 100 for z in self.z):
            raise ValueError("UMA requires atomic numbers in 1..99")
        if self.task not in TASKS[model]:
            raise ValueError(f"{model} does not support {self.task}")
        if type(self.spin) is not int or not 0 <= self.spin <= 100:
            raise ValueError("spin must be an integer in 0..100")
        if type(self.charge) is not int or abs(self.charge) > 100:
            raise ValueError("charge must be an integer in -100..100")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_hash(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


class Weights:
    """Request parameters in lowering order and account for every EMA tensor."""

    def __init__(self, state):
        self.state = state
        self.records = {}
        self.pending = []

    def read(self, name, shape):
        return self.state[name]

    def take(self, name, *shape, buffer=False):
        if name in self.records:
            raise ValueError(f"duplicate tensor {name}")
        x = np.asarray(self.read(name, shape))
        if x.shape != shape or x.dtype not in ([np.float32, np.float64] if buffer else [np.float32]):
            raise ValueError(f"{name} expected {shape} FP32, got {x.shape} {x.dtype}")
        if not np.isfinite(x).all():
            raise ValueError(f"nonfinite {name}")
        self.records[name] = dict(shape=shape, dtype=str(x.dtype), sha256=array_hash(x))
        self.pending.append(name)
        return x

    def check(self):
        unused = self.state.keys() - self.records.keys()
        if unused or self.pending:
            raise ValueError(f"unhandled tensors {sorted(unused)} {self.pending}")


class Program:
    def __init__(self, shape, system, weights):
        system.validate(shape.model)
        self.shape, self.system, self.weights = shape, system, weights
        self.c, self.l = shape.channels, shape.degree
        self.node_width = (self.l + 1) ** 2 * self.c
        self.edge_l = [l for m in (0, 1, -1, 2, -2)
                       for l in range(abs(m), self.l + 1)]
        self.ops, self.blobs, self.outputs = [], [], {}
        self.scope = "input"

    def op(self, kind, a=0, b=0, *, width=None, edge=None, p=0, q=0, coeff=0., data=()):
        edge = self.ops[a]["edge"] if edge is None else edge
        width = self.ops[a]["width"] if width is None else width
        values = np.concatenate([np.ravel(x) for x in data]).astype("<f4", copy=False) if data else np.empty(0, "<f4")
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite {self.scope}/{kind}")
        i = len(self.ops)
        self.blobs.append(values)
        self.ops.append(dict(id=i, name=f"{self.scope}/{kind}/{i}", kind=kind, edge=edge,
                             width=width, a=a, b=b, p=p, q=q, coeff=coeff,
                             source=self.weights.pending, dtype="float32", shape=[int(values.size)],
                             sha256=array_hash(values)))
        self.weights.pending = []
        return i

    def cat(self, *parts):
        result = parts[0]
        for y in parts[1:]:
            result = self.op("cat", result, y, width=self.ops[result]["width"] + self.ops[y]["width"])
        return result

    def gemm(self, x, mat, bias=None, repeat=1):
        out, inp = mat.shape
        if self.ops[x]["width"] != inp * repeat:
            raise ValueError(f"wrong GEMM width for {self.scope}")
        if bias is None:
            bias = np.zeros(out, np.float32)
        return self.op("gemm", x, width=out * repeat, p=repeat, data=(mat, bias))

    def linear(self, x, name, out):
        w = self.weights.take(name + ".weight", out, self.ops[x]["width"])
        bias = self.weights.take(name + ".bias", out)
        return self.gemm(x, w, bias)

    def radial(self, path, out):
        x, c = self.edge, self.c
        for k in (0, 3):
            x = self.linear(x, path + f".net.{k}", c)
            w = self.weights.take(path + f".net.{k+1}.weight", c)
            b = self.weights.take(path + f".net.{k+1}.bias", c)
            x = self.op("silu", self.op("ln", x, coeff=1e-5, data=(w, b)))
        return self.linear(x, path + ".net.6", out)

    def rms(self, x, path):
        w = self.weights.take(path + ".affine_weight", self.l + 1, self.c)
        b = self.weights.take(path + ".affine_bias", self.c)
        return self.op("rms", x, coeff=1e-5, data=(w, b))

    def conditioning(self):
        """Fold CSD and composition routing only, never position-dependent features."""
        s, c, k = self.system, self.c, self.shape.experts
        take = self.weights.take
        def dense(name, x, out):
            mat = take("backbone." + name + ".weight", out, x.size)
            bias = take("backbone." + name + ".bias", out)
            y = mat @ x + bias
            return y / (1 + np.exp(-y))

        charge = take("backbone.charge_embedding.rand_emb.weight", 201, c)[s.charge + 100]
        spin = take("backbone.spin_embedding.rand_emb.weight", 101, c)[s.spin]
        embeddings = {t: take(f"backbone.dataset_embedding.dataset_emb_dict.{t}.weight", 1, c)[0]
                      for t in TASKS[self.shape.model]}
        csd = dense("mix_csd", np.concatenate([charge, spin, embeddings[s.task]]), c)
        comp = take("backbone.composition_embedding.weight", 100, c)[list(s.z)].mean(0)
        router = np.concatenate([comp, csd])
        for i in (0, 2, 4):
            router = dense(f"routing_mlp.{i}", router, k if i == 4 else 2*k)
        logits = np.exp(router - router.max())
        self.alpha = logits / logits.sum() + np.float32(0.005)
        self.routing_sources = self.weights.pending
        self.weights.pending = []
        return csd

    def initial(self):
        z, c, l, basis = list(self.system.z), self.c, self.l, self.shape.basis
        take = self.weights.take
        csd = self.conditioning()
        zero = np.zeros((len(z), self.node_width), np.float32)
        zero[:, :c] = csd
        self.csd = self.op("const", width=self.node_width, edge=False, data=(zero,))
        zero[:, :c] += take("backbone.sphere_embedding.weight", 100, c)[z]
        atom = self.op("const", width=self.node_width, edge=False, data=(zero,))
        src = take("backbone.source_embedding.weight", 100, c)[z]
        dst = take("backbone.target_embedding.weight", 100, c)[z]
        # torch.linspace constructs the second half from the endpoint.
        step = np.float32(6 / (basis - 1))
        centers = np.array([i * float(step) if i < basis // 2 else
                            6 - (basis - i - 1) * float(step) for i in range(basis)], np.float32)
        self.edge = self.op("edge", width=basis + 2*c, edge=True, p=basis, q=c,
                            coeff=-0.5 / (2 * float(step)) ** 2, data=(centers, src, dst))
        self.scope = "edge_degree_embedding"
        radial = self.radial("backbone.edge_degree_embedding.rad_func", (l+1)*c)
        scattered = self.op("scatter", radial, edge=False, width=self.node_width, coeff=0.2)
        return self.op("add", atom, scattered)

    def so2(self, x, path, first):
        """Realify the complex m>0 linear map after exact expert mixing."""
        c, l = self.c, self.l
        cin = c*2 if first else c
        if first:
            radial = self.radial(path + ".rad_func", 3*l*cin)
        offset, roffset, blocks, gates = 0, 0, [], None
        for m in (0, 1, 2):
            k = l + 1 - m
            n_in = k * cin
            block_width = n_in * (2 if m else 1)
            block = self.op("slice", x, p=offset, width=block_width)
            offset += block_width
            if first:
                mul = self.op("slice", radial, p=roffset, width=n_in)
                roffset += n_in
                block = self.op("mul", block, self.cat(mul, mul) if m else mul)
            fc = path + (f".so2_m_conv.{m-1}.fc" if m else ".fc_m0")
            n_out = 2*k*c if m else (k + (l if first else 0))*c
            experts = self.weights.take(fc + ".weights", self.shape.experts, n_out, n_in)
            mat = np.einsum("e,eoi->oi", self.alpha, experts)
            if m:
                real, imag = np.split(mat, 2)
                block = self.gemm(block, np.block([[real, -imag], [imag, real]]))
            else:
                block = self.gemm(block, mat, self.weights.take(fc + ".bias", n_out))
                if first:
                    gates = self.op("slice", block, width=l*c)
                    block = self.op("slice", block, p=l*c, width=k*c)
            blocks.append(block)
        if offset != self.ops[x]["width"]:
            raise ValueError(f"wrong m widths for {path}")
        values = self.cat(*blocks)
        if first:
            return self.op("gate", values, gates, data=(np.array(self.edge_l[1:])-1,))
        return values

    def so3(self, x, path):
        c = self.c
        weights = self.weights.take(path + ".weight", self.l+1, c, c)
        bias = self.weights.take(path + ".bias", c)
        sources = self.weights.pending
        self.weights.pending = []
        blocks = []
        for l, w in enumerate(weights):
            r = 2*l + 1
            block = self.op("slice", x, p=l*l*c, width=r*c)
            self.weights.pending = sources[:1] if l else sources
            blocks.append(self.gemm(block, w, None if l else bias, r))
        return self.cat(*blocks)

    def layer(self, i, x):
        c, l = self.c, self.l
        self.scope = f"blocks.{i}"
        name = "backbone." + self.scope
        node = self.op("add", self.rms(x, name + ".norm_1"), self.csd)
        y = self.op("gather", node, width=len(self.edge_l)*2*c, edge=True)
        y = self.so2(y, name + ".edge_wise.so2_conv_1", True)
        y = self.so2(y, name + ".edge_wise.so2_conv_2", False)
        y = self.op("scatter", y, edge=False, width=self.node_width, coeff=1.0)
        residual = self.op("add", x, y)
        a = self.rms(residual, name + ".norm_2")
        path = name + ".atom_wise"
        scalar = self.op("slice", a, width=c)
        gates = self.op("silu", self.linear(scalar, path + ".scalar_mlp.0", l*c))
        b = self.so3(a, path + ".so3_linear_1")
        b = self.op("gate", b, gates, data=([math.isqrt(j)-1 for j in range(1, (l+1)**2)],))
        b = self.so3(b, path + ".so3_linear_2")
        x = self.op("add", residual, b)
        self.outputs[self.scope] = x
        for channels, target in ((self.shape.charge_channels, self.system.charge),
                                 (self.shape.spin_channels, self.system.spin-1)):
            if channels:
                if list(channels) != list(range(channels[0], channels[-1]+1)) or not 0 <= channels[0] <= channels[-1] < c:
                    raise ValueError(f"invalid balance channels {channels}")
                x = self.op("balance", x, p=channels[0], q=channels[-1]+1, coeff=target)
        return x

    def build(self):
        x = self.initial()
        self.outputs["edge_degree_embedding"] = x
        for i in range(self.shape.layers):
            x = self.layer(i, x)
        self.scope = "norm"
        x = self.rms(x, "backbone.norm")
        self.outputs["norm"] = x
        self.scope = "energy_block"
        x = self.op("slice", x, width=self.c)
        for k, out in [(0, self.c), (2, self.c), (4, 1)]:
            name = f"output_heads.energyandforcehead.head.energy_block.{k}"
            if self.shape.task_heads:
                tasks = TASKS[self.shape.model]
                w = self.weights.take(name + ".weights", len(tasks), out, self.c)
                x = self.gemm(x, w[tasks.index(self.system.task)], self.weights.take(name + ".bias", out))
            else:
                x = self.linear(x, name, out)
            if k < 4:
                x = self.op("silu", x)
        self.outputs["energy_block"] = x
        self.weights.check()
        return self

    def write(self, path, scale, offset, provenance, *, isolated_lookup=False, atom_energy=None):
        path = Path(path)
        n = len(self.system.z)
        task = self.system.task.encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not math.isfinite(scale) or not math.isfinite(offset) or scale <= 0:
            raise ValueError("invalid energy scale/offset")
        # Only older checkpoints need a lookup for a single nonperiodic atom.
        # Periodic single atoms always use their (possibly nonempty) graph.
        if n == 1 and isolated_lookup:
            if atom_energy is None:
                self.ops[0].update(p=2)
            else:
                value = float(np.float32(atom_energy))
                if not math.isfinite(value):
                    raise ValueError("nonfinite single-atom reference")
                self.ops[0].update(p=1, coeff=value)
        with path.open("wb") as f:
            f.write(struct.pack("<8s5Ifdd", b"NETUMA01", n, self.l, self.c, 300,
                                len(self.ops), 6.0, scale, offset))
            f.write(struct.pack(f"<{n}II", *self.system.z, len(task)))
            f.write(task)
            f.write(struct.pack("<ii", self.system.charge, self.system.spin))
            for op, w in zip(self.ops, self.blobs):
                f.write(struct.pack("<8If", OP_NAMES.index(op["kind"]), op["edge"], op["width"],
                                    op["a"], op["b"], op["p"], op["q"], len(w), op["coeff"]))
                op["offset_bytes"] = f.tell()
                f.write(w)
        manifest = dict(format="NETUMA01", source=SOURCE, sha256=digest(path),
                        system=asdict(self.system), model=asdict(self.shape),
                        scale=scale, offset=offset, provenance=provenance,
                        units=dict(energy="eV", force="eV/angstrom", position="angstrom"),
                        routing_sources=self.routing_sources, routing=self.alpha.tolist(),
                        parameters=self.weights.records, outputs=self.outputs, ops=self.ops)
        Path(str(path) + ".json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        return manifest
