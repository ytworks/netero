"""Serialize both eSCN families without specializing to an atomic system."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import SOURCE

SMALL = "uma-s-1p2p1"
MEDIUM = "uma-m-1p1"
COMMON = ("oc20", "odac", "omat", "omc", "omol")
TASKS = {MEDIUM: COMMON, SMALL: tuple(sorted((*COMMON, "oc22", "oc25")))}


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
    """Account for every input EMA tensor exactly once, including basis buffers."""

    def __init__(self, state):
        self.state = state
        self.records = {}

    def read(self, name, shape):
        return self.state[name]

    def take(self, name, *shape, buffer=False):
        if name in self.records:
            raise ValueError(f"duplicate tensor {name}")
        x = np.asarray(self.read(name, shape))
        if x.shape != shape or x.dtype not in ([np.float32, np.float64] if buffer else [np.float32]):
            raise ValueError(f"{name} expected {shape} FP32, got {x.shape} {x.dtype}")
        x = np.ascontiguousarray(x)
        flat = x.reshape(-1)
        if any(not np.isfinite(flat[i:i+(1 << 20)]).all() for i in range(0, flat.size, 1 << 20)):
            raise ValueError(f"nonfinite {name}")
        self.records[name] = dict(shape=shape, dtype=str(x.dtype), sha256=array_hash(x))
        return x

    def check(self):
        unused = self.state.keys() - self.records.keys()
        if unused:
            raise ValueError(f"unhandled tensors {sorted(unused)}")


def tensor_layout(shape):
    """Ordered EMA names and exact row-major extents. No slicing or multiplication."""
    c, l, k = shape.channels, shape.degree, shape.experts

    def linear(path, out, inp):
        yield path + ".weight", (out, inp)
        yield path + ".bias", (out,)

    def radial(path, out):
        yield from linear(path + ".net.0", c, shape.basis + 2*c)
        yield from linear(path + ".net.3", c, c)
        yield from linear(path + ".net.6", out, c)
        for layer in (1, 4):
            yield f"{path}.net.{layer}.weight", (c,)
            yield f"{path}.net.{layer}.bias", (c,)

    def rms(path):
        yield path + ".affine_weight", (l+1, c)
        yield path + ".affine_bias", (c,)

    yield "backbone.charge_embedding.rand_emb.weight", (201, c)
    yield "backbone.spin_embedding.rand_emb.weight", (101, c)
    for task in TASKS[shape.model]:
        yield f"backbone.dataset_embedding.dataset_emb_dict.{task}.weight", (1, c)
    yield from linear("backbone.mix_csd", c, 3*c)
    yield "backbone.composition_embedding.weight", (100, c)
    yield from linear("backbone.routing_mlp.0", 2*k, 2*c)
    yield from linear("backbone.routing_mlp.2", 2*k, 2*k)
    yield from linear("backbone.routing_mlp.4", k, 2*k)
    for name in ("sphere", "source", "target"):
        yield f"backbone.{name}_embedding.weight", (100, c)
    yield from radial("backbone.edge_degree_embedding.rad_func", (l+1)*c)
    for i in range(shape.layers):
        block = f"backbone.blocks.{i}"
        yield from rms(block + ".norm_1")
        yield from rms(block + ".norm_2")
        for j in (1, 2):
            conv = f"{block}.edge_wise.so2_conv_{j}"
            cin = 2*c if j == 1 else c
            if j == 1:
                yield from radial(conv + ".rad_func", 3*l*cin)
            for m in range(3):
                levels = l+1-m
                fc = conv + (f".so2_m_conv.{m-1}.fc" if m else ".fc_m0")
                out = (2*levels if m else levels + (l if j == 1 else 0))*c
                yield fc + ".weights", (k, out, levels*cin)
                if m == 0:
                    yield fc + ".bias", (out,)
        yield from linear(block + ".atom_wise.scalar_mlp.0", l*c, c)
        for j in (1, 2):
            path = f"{block}.atom_wise.so3_linear_{j}"
            yield path + ".weight", (l+1, c, c)
            yield path + ".bias", (c,)
    yield from rms("backbone.norm")
    for i, out in ((0, c), (2, c), (4, 1)):
        head = f"output_heads.energyandforcehead.head.energy_block.{i}"
        if shape.task_heads:
            yield head + ".weights", (len(TASKS[shape.model]), out, c)
            yield head + ".bias", (out,)
        else:
            yield from linear(head, out, c)


def layer_names(shape):
    return ["edge_degree_embedding", *(f"blocks.{i}" for i in range(shape.layers)), "norm", "energy_block"]


def _string(stream, text):
    data = text.encode("ascii")
    stream.write(struct.pack("<I", len(data)))
    stream.write(data)


def _constants(stream, name, table):
    _string(stream, name)
    scale, mean = table["rmsd"], table["normalizer_mean"]
    if not math.isfinite(scale) or not math.isfinite(mean) or scale <= 0:
        raise ValueError(f"invalid normalizer for {name}")
    refs = table["element_refs"]
    if not refs:
        raise ValueError(f"no element references for {name}")
    stream.write(struct.pack("<ddI", scale, mean, len(refs)))
    for z, value in sorted(refs.items()):
        if not (1 <= z < 100 and math.isfinite(value)):
            raise ValueError(f"invalid element reference for {name}")
        stream.write(struct.pack("<Id", z, value))
    # Charge 101 denotes a charge-independent legacy table entry.
    atoms = table["isolated"]
    stream.write(struct.pack("<I", len(atoms)))
    for z, q, value in atoms:
        if not (1 <= z < 100 and -100 <= q <= 101 and math.isfinite(value)):
            raise ValueError(f"invalid isolated atom reference for {name}")
        stream.write(struct.pack("<Iif", z, q, value))


def write_model(path, shape, weights, constants, provenance):
    """Stream one full family to disk. A failed conversion never replaces the model."""
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tasks = TASKS[shape.model]
    layout = list(tensor_layout(shape))
    if set(constants) != set(tasks):
        raise ValueError(f"expected task constants for all {tasks}")
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as out:
        work = Path(out.name)
    try:
        with work.open("wb") as stream:
            stream.write(b"NETUMA02")
            _string(stream, shape.model)
            _string(stream, SOURCE)
            _string(stream, provenance.get("checkpoint_sha256") or "")
            stream.write(struct.pack("<6IfI", shape.degree, shape.layers, shape.channels, shape.experts,
                                     shape.basis, 300, 6., len(tasks)))
            for task in tasks:
                _constants(stream, task, constants[task])
            stream.write(struct.pack("<I", len(layout)))
            for name, dims in layout:
                matrix = weights.take(name, *dims)
                _string(stream, name)
                stream.write(struct.pack(f"<I{len(dims)}IQ", len(dims), *dims, matrix.nbytes))
                weights.records[name]["offset_bytes"] = stream.tell()
                stream.write(matrix.astype("<f4", copy=False))
                del matrix
            weights.check()
        manifest = dict(format="NETUMA02", source=SOURCE, sha256=digest(work),
                        model=asdict(shape), tasks=list(tasks), provenance=provenance,
                        units=dict(energy="eV", force="eV/angstrom", position="angstrom"),
                        parameters=weights.records, outputs=layer_names(shape),
                        constants=constants)
        metadata = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        work.replace(path)
        Path(str(path) + ".json").write_text(metadata)
        return manifest
    finally:
        work.unlink(missing_ok=True)
