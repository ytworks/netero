"""Convert a trusted local FAIR-Chem EMA checkpoint to a frozen native model."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from .checkpoint import cpu_torch, synthetic_config
from .fixture import add_system_args, system_args
from .lower import MEDIUM, SHAPES, SMALL, TASKS, Program, Weights, digest


def verify(path, sha256):
    if digest(path) != sha256:
        raise ValueError(f"checkpoint SHA-256 mismatch: {path}")


def canonical_ema(state):
    """Match FAIR-Chem's unwrapped, DataParallel and DDP EMA state dictionaries."""
    for prefix in ("", "module.", "module.module."):
        roots = (prefix + "backbone.", prefix + "output_heads.")
        if state and all(name.startswith(roots) for name in state):
            return prefix, {name[len(prefix):]: tensor for name, tensor in state.items()}
    raise ValueError("empty EMA or inconsistent/unknown EMA tensor prefixes")


def check_config(config, shape):
    """Require the documented conservative, untruncated two-stage network."""
    expected = synthetic_config(shape)
    b = dict(config["backbone"])
    h = config["heads"]
    if set(h) != {"energyandforcehead"}:
        raise ValueError("unknown heads")
    head = dict(h["energyandforcehead"])
    if config.get("_target_") != expected["_target_"] or config.get("pass_through_head_outputs") is not True:
        raise ValueError("expected a HydraModel with pass-through head outputs")
    if config.get("finetune_config") or set(config) - {
        "_target_", "backbone", "heads", "model_id", "pass_through_head_outputs",
        "otf_graph", "freeze_backbone", "supports_single_atoms", "finetune_config"
    }:
        raise ValueError("unsupported top-level model configuration")
    if shape.model == SMALL:
        if config.get("model_id") != "UMA-S-1.2.1" or not config.get("supports_single_atoms"):
            raise ValueError("expected UMA-S-1.2.1")
    else:
        if config.get("model_id") not in (None, "UMA-1.1") or str(b.get("model_version")) != "1.1":
            raise ValueError("expected a legacy 1.1 medium checkpoint")
        b["model_version"] = 1.1
    if b.get("model") == "escnmd_moe_backbone":
        b["model"] = expected["backbone"]["model"]
    if "dataset_list" in b:
        if b.get("dataset_mapping") is not None or len(set(b["dataset_list"])) != len(b["dataset_list"]):
            raise ValueError("ambiguous dataset mapping")
        b["dataset_mapping"] = {t: t for t in b.pop("dataset_list")}
    if shape.model == MEDIUM:
        head["dataset_names"] = sorted(head.get("dataset_names", []))
    for section, obj, required in (("backbone", b, expected["backbone"]),
                                   ("head", head, expected["heads"]["energyandforcehead"])):
        for key, value in required.items():
            if obj.get(key) != value:
                raise ValueError(f"unsupported {section}.{key}: {obj.get(key)!r}, expected {value!r}")
    # Options with operational effects are admitted only if semantically identical.
    defaults = dict(use_dataset_embedding=True, use_global_embedding=False, layers_moe=None,
                    moe_single=False, moe_type="so2", moe_expert_coefficient_norm="softmax",
                    direct_stress=False, regress_hessian=False, spin_balanced_channels=None,
                    use_quaternion_wigner=True, radius_pbc_version=2, execution_mode="general")
    if shape.model == MEDIUM:
        defaults["charge_balanced_channels"] = None
    for key, value in defaults.items():
        if b.get(key, value) != value:
            raise ValueError(f"unsupported {key}")
    unused = set(b) - set(expected["backbone"]) - set(defaults) - {
        "otf_graph", "always_use_pbc", "use_pbc_single", "use_pbc", "moe_dropout",
        "composition_dropout", "dataset_emb_grad", "cs_emb_grad", "activation_checkpointing",
        "edge_chunk_size", "num_sphere_samples", "grid_resolution", "use_cuda_graph_wigner",
    }
    if unused or set(head) != set(expected["heads"]["energyandforcehead"]):
        raise ValueError(f"unhandled backbone / head config {sorted(unused)}")


def task_parameters(tasks, system, model):
    """Parse FAIR-Chem task constants without executing Hydra configuration."""
    by_name = {}
    for task in tasks:
        prop = task["property"]
        if prop not in ("energy", "forces", "stress"):
            raise ValueError(f"unknown property {prop}")
        if prop != "stress":
            spec = task["out_spec"]
            level, width = ("system", 1) if prop == "energy" else ("atom", 3)
            if task["level"] != level or list(spec["dim"]) != [width] or spec["dtype"] != "float32":
                raise ValueError(f"unsupported {prop} output for {task['name']}")
        for dataset in task["datasets"]:
            if dataset not in TASKS[model] or (dataset, prop) in by_name:
                raise ValueError(f"unknown or ambiguous task {dataset}.{prop}")
            by_name[dataset, prop] = task
    if any((system.task, p) not in by_name for p in ("energy", "forces")):
        raise ValueError(f"missing energy or forces for {system.task}")
    energy, forces = (by_name[system.task, p] for p in ("energy", "forces"))
    e_norm, f_norm = energy["normalizer"], forces["normalizer"]
    for norm in (e_norm, f_norm):
        if norm["_target_"] != "fairchem.core.modules.normalization.normalizer.Normalizer":
            raise ValueError("unsupported normalizer")
    scale = float(np.float32(e_norm["rmsd"]))
    mean = float(np.float32(e_norm.get("mean", 0.)))
    if (float(np.float32(f_norm["rmsd"])) != scale or f_norm.get("mean", 0.) != 0.
            or forces.get("element_references") is not None):
        raise ValueError("forces inconsistent with the coordinate derivative of energy")
    refs = np.zeros(100, np.float64)
    element = energy.get("element_references")
    if element is not None:
        if element["_target_"] != "fairchem.core.modules.normalization.element_references.ElementReferences":
            raise ValueError("unsupported element reference")
        values = element["element_references"]
        if values["_target_"] != "torch.DoubleTensor" or len(values["_args_"]) != 1:
            raise ValueError("expected FP64 element reference table")
        refs = np.asarray(values["_args_"][0], np.float64)
    if refs.ndim != 1 or max(system.z) >= len(refs) or not np.isfinite(refs[list(system.z)]).all():
        raise ValueError("invalid or missing element reference")
    if not math.isfinite(scale) or not math.isfinite(mean) or scale <= 0:
        raise ValueError("invalid normalizer")
    atoms = refs[list(system.z)].tolist()
    return scale, mean + sum(atoms), dict(element_refs=atoms, normalizer_mean=mean, rmsd=scale,
                                           energy_unit="eV", force_unit="eV/A")


def atom_lookup(data, system):
    """FAIR-Chem's older isolated-atom branch indexes by atomic number and charge."""
    key = system.task
    refs = data.get(key + "_elem_refs", data.get(key, {}))
    value = refs.get(system.z[0]) if isinstance(refs, dict) else refs[system.z[0]]
    if isinstance(value, dict):
        value = value.get(system.charge)
    return value


def convert(path, sha256, model, system, out, tiny=False, atom_refs=None, form_refs=None):
    verify(path, sha256)
    system.validate(model)
    torch = cpu_torch()
    from fairchem.core.models.uma import escn_md
    from omegaconf import OmegaConf

    # torch.load unpickles Python objects. Accept only caller-trusted, pinned input.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    seed = getattr(checkpoint, "netero_synthetic_seed", None)
    shape = SHAPES[model]
    if tiny:
        if seed is None:
            raise ValueError("tiny models are only available for generated fixtures")
        shape = replace(shape, channels=8, experts=4, basis=8)
    config = checkpoint.model_config
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    check_config(config, shape)
    scale, offset, constants = task_parameters(checkpoint.tasks_config, system, model)
    state = dict(checkpoint.ema_state_dict)
    if "n_averaged" not in state or state.pop("n_averaged").numel() != 1:
        raise ValueError("invalid EMA averaging count")
    prefix, state = canonical_ema(state)
    weights = Weights({key: tensor.detach().numpy() for key, tensor in state.items()})
    # These immutable matrices belong to the Euler path. The native path uses
    # its equivalent real Wigner basis, verified against the same release.
    jd = torch.load(Path(escn_md.__file__).with_name("Jd.pt"), map_location="cpu", weights_only=True)
    for l in range(shape.degree + 1):
        name = f"backbone.Jd_{l}"
        matrix = weights.take(name, 2*l + 1, 2*l + 1, buffer=True)
        if not np.allclose(matrix, jd[l].numpy(), rtol=0, atol=1e-7):
            raise ValueError(f"{name} does not match pinned FAIR-Chem basis")
    basis_buffers = weights.pending
    weights.pending = []
    program = Program(shape, system, weights).build()
    isolated = not config.get("supports_single_atoms", False)
    atom_energy = None
    if isolated and len(system.z) == 1 and atom_refs is not None:
        import yaml
        atom_energy = atom_lookup(yaml.safe_load(atom_refs.read_text()), system)
    provenance = dict(kind=("tiny" if tiny else "synthetic") if seed is not None else "checkpoint",
                      seed=seed, checkpoint_sha256=sha256, weights="ema_state_dict", ema_prefix=prefix,
                      config=config, constants=constants, basis_buffers=basis_buffers,
                      reference_tables={p.name: digest(p) for p in (atom_refs, form_refs) if p})
    return program.write(out, scale, offset, provenance,
                         isolated_lookup=isolated, atom_energy=atom_energy)


def add_checkpoint_args(parser):
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted local FAIR-Chem .pt file")
    parser.add_argument("--sha256", required=True, help="expected digest of the trusted checkpoint")
    parser.add_argument("--atom-refs", type=Path)
    parser.add_argument("--form-refs", type=Path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_system_args(parser)
    add_checkpoint_args(parser)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    manifest = convert(args.checkpoint, args.sha256, args.model, system_args(args),
                       args.out, args.tiny, args.atom_refs, args.form_refs)
    print(json.dumps({k: manifest[k] for k in ("model", "sha256", "scale", "offset")}))


if __name__ == "__main__":
    main()
