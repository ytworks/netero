"""Convert a trusted local FAIR-Chem EMA checkpoint to a system-independent model."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import reference_table_roles
from .checkpoint import cpu_torch, synthetic_config
from .fixture import add_model_args
from .lower import MEDIUM, SHAPES, SMALL, TASKS, Weights, digest, write_model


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


# A closed set of fields known to describe training or Hydra construction.
# Never pass their values to the log (the logger config may contain tokens).
TRAINING_KEYS = frozenset({
    "logger", "logging", "log_every_n_steps", "metrics", "optimizer", "optimizer_fn",
    "lr_scheduler", "scheduler", "loss_fn", "train_on_free_atoms", "eval_on_free_atoms",
    "run_name", "training_step", "epoch", "seed", "weight_decay",
})
STRESS_MODULE = "fairchem.core.models.uma.escn_md.MLP_Stress_Head"


def _options(mapping, scope, ignored):
    result = dict(mapping)
    for key in list(result):
        value = result[key]
        if key in TRAINING_KEYS:
            ignored.append(f"{scope}.{key}")
        elif ((key == "_recursive_" and type(value) is bool)
              or (key == "_convert_" and value in ("none", "partial", "object", "all"))
              or (key == "_partial_" and value is False)
              or (key == "_args_" and value == [])):
            ignored.append(f"{scope}.{key}")
        else:
            continue
        del result[key]
    return result


def check_config(config, shape):
    """Validate all options affecting energy, forces, routing or atom handling."""
    expected = synthetic_config(shape)
    ignored = []
    config = _options(config, "model", ignored)
    b = _options(config["backbone"], "backbone", ignored)
    h = config["heads"]
    if "energyandforcehead" not in h:
        raise ValueError("missing energyandforcehead in heads")
    auxiliary = {}
    for name, definition in h.items():
        if name == "energyandforcehead":
            continue
        entry = _options(definition, "heads." + name, ignored)
        # This pinned module reads the backbone and emits only {"stress": ...}.
        # Never infer independence from a name like "stress" alone.
        if (not name.isidentifier() or entry.get("module") != STRESS_MODULE
                or entry.get("reduce", "mean") not in ("sum", "mean")
                or set(entry) - {"module", "reduce"}):
            raise ValueError(f"unsupported auxiliary heads entry {name}")
        auxiliary[name] = entry
    head = _options(h["energyandforcehead"], "heads.energyandforcehead", ignored)
    if head.get("wrap_property") is True:
        del head["wrap_property"]  # explicit default in DatasetSpecific*Wrapper
    kwargs = _options(head.get("head_kwargs", {}), "heads.energyandforcehead.head_kwargs", ignored)
    if kwargs.get("reduce") == "sum":
        del kwargs["reduce"]
    if "prefix" in kwargs and kwargs["prefix"] is None:
        del kwargs["prefix"]
    head["head_kwargs"] = kwargs
    if config.get("_target_") != expected["_target_"] or config.get("pass_through_head_outputs") is not True:
        raise ValueError("expected a HydraModel with pass-through head outputs")
    unknown_top = set(config) - {
        "_target_", "backbone", "heads", "model_id", "pass_through_head_outputs",
        "otf_graph", "freeze_backbone", "supports_single_atoms", "finetune_config"
    }
    if config.get("finetune_config") is not None or unknown_top:
        raise ValueError(f"unsupported top-level model configuration {sorted(unknown_top)}")
    if shape.model == SMALL:
        if config.get("model_id") != "UMA-S-1.2.1" or config.get("supports_single_atoms") is not True:
            raise ValueError("expected UMA-S-1.2.1")
    else:
        if (config.get("model_id") not in (None, "UMA-1.1") or str(b.get("model_version")) != "1.1"
                or config.get("supports_single_atoms", False) is not False):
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
    if type(b.get("regress_stress")) is bool:
        # MLP_EFS_Head computes the same energy gradient with or without stress.
        expected["backbone"]["regress_stress"] = b["regress_stress"]
    for section, obj, required in (("backbone", b, expected["backbone"]),
                                   ("head", head, expected["heads"]["energyandforcehead"])):
        for key, value in required.items():
            if obj.get(key) != value:
                raise ValueError(f"unsupported {section}.{key}: {obj.get(key)!r}, expected {value!r}")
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
    unknown_head = set(head) - set(expected["heads"]["energyandforcehead"])
    if unused or unknown_head:
        raise ValueError(f"unhandled backbone / head config {sorted(unused | unknown_head)}")
    config["backbone"] = b
    config["heads"] = dict(energyandforcehead=head, **auxiliary)
    return dict(config=config, ignored_options=sorted(ignored), auxiliary_stress_heads=sorted(auxiliary))


def account_auxiliary(weights, names, channels):
    """Validate, hash and explicitly classify every independent stress tensor."""
    for name in names:
        root = "output_heads." + name
        for layer in (0, 2, 4):
            out = 1 if layer == 4 else channels
            weights.take(f"{root}.scalar_block.{layer}.weight", out, channels)
            weights.take(f"{root}.scalar_block.{layer}.bias", out)
        weights.take(root + ".l2_linear.weight", 3, 1, channels)
        weights.take(root + ".l2_linear.bias", 1)
    for record in weights.records.values():
        record["role"] = "stress_only"


def _isolated_entries(data, task):
    """Convert legacy lookup rows. A scalar per element applies to every charge."""
    refs = data.get(task + "_elem_refs", data.get(task, {}))
    entries = []
    for z in range(1, 100):
        row = refs.get(z) if isinstance(refs, dict) else (refs[z] if z < len(refs) else None)
        if row is None:
            continue
        if not isinstance(row, dict):
            entries.append((z, 101, float(np.float32(row))))
            continue
        for charge, value in sorted(row.items()):
            if type(charge) is not int or not -100 <= charge <= 100:
                raise ValueError(f"invalid isolated atom charge {charge}")
            if value is not None:
                entries.append((z, charge, float(np.float32(value))))
    return entries


def _normalization(energy, forces):
    e_norm, f_norm = energy["normalizer"], forces["normalizer"]
    for norm in (e_norm, f_norm):
        if norm["_target_"] != "fairchem.core.modules.normalization.normalizer.Normalizer":
            raise ValueError("unsupported normalizer")
    scale = float(np.float32(e_norm["rmsd"]))
    mean = float(np.float32(e_norm.get("mean", 0.)))
    if (float(np.float32(f_norm["rmsd"])) != scale or f_norm.get("mean", 0.) != 0.
            or forces.get("element_references") is not None):
        raise ValueError("forces inconsistent with the coordinate derivative of energy")
    if not math.isfinite(scale) or not math.isfinite(mean) or scale <= 0:
        raise ValueError("invalid normalizer")
    refs = np.zeros(100, np.float64)
    element = energy.get("element_references")
    if element is not None:
        if element["_target_"] != "fairchem.core.modules.normalization.element_references.ElementReferences":
            raise ValueError("unsupported element reference")
        values = element["element_references"]
        if values["_target_"] != "torch.DoubleTensor" or len(values["_args_"]) != 1:
            raise ValueError("expected FP64 element reference table")
        refs = np.asarray(values["_args_"][0], np.float64)
    if refs.ndim != 1 or len(refs) < 2 or not np.isfinite(refs[1:100]).all():
        raise ValueError("invalid or missing element references")
    return dict(rmsd=scale, normalizer_mean=mean,
                element_refs={z: float(refs[z]) for z in range(1, min(len(refs), 100))})


def task_parameters(tasks, model, atom_refs=None):
    """Collect every supported task, without specializing to any one composition."""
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
    tables = {}
    for name in TASKS[model]:
        if any((name, p) not in by_name for p in ("energy", "forces")):
            raise ValueError(f"missing energy or forces for {name}")
        table = _normalization(by_name[name, "energy"], by_name[name, "forces"])
        table["isolated"] = _isolated_entries(atom_refs or {}, name) if model == MEDIUM else []
        tables[name] = table
    return tables


def convert(path, sha256, model, out, tiny=False, atom_refs=None, form_refs=None):
    verify(path, sha256)
    roles = reference_table_roles(atom_refs, form_refs)
    if Path(out).resolve() == Path(path).resolve():
        raise ValueError("output would overwrite the original checkpoint")
    torch = cpu_torch()
    import yaml
    from fairchem.core.models.uma import escn_md
    from omegaconf import OmegaConf

    # Only caller-trusted, SHA-pinned local files. Preserve file-backed EMA
    # storage until each tensor has been checked and copied to the output.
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
    audit = check_config(config, shape)
    constants = task_parameters(checkpoint.tasks_config, model,
                                yaml.safe_load(atom_refs.read_text()) if atom_refs else None)
    state = dict(checkpoint.ema_state_dict)
    if "n_averaged" not in state or state.pop("n_averaged").numel() != 1:
        raise ValueError("invalid EMA averaging count")
    prefix, state = canonical_ema(state)
    weights = Weights({key: tensor.detach().numpy() for key, tensor in state.items()})
    account_auxiliary(weights, audit["auxiliary_stress_heads"], shape.channels)
    # The native implementation uses an equivalent real Wigner basis. Check
    # immutable Euler basis buffers and record them without shipping duplicates.
    jd = torch.load(Path(escn_md.__file__).with_name("Jd.pt"), map_location="cpu", weights_only=True)
    for l in range(shape.degree + 1):
        name = f"backbone.Jd_{l}"
        matrix = weights.take(name, 2*l + 1, 2*l + 1, buffer=True)
        if not np.allclose(matrix, jd[l].numpy(), rtol=0, atol=1e-7):
            raise ValueError(f"{name} does not match pinned FAIR-Chem basis")
        weights.records[name]["role"] = "verified_basis"
    provenance = dict(kind=("tiny" if tiny else "synthetic") if seed is not None else "checkpoint",
                      seed=seed, checkpoint_sha256=sha256, weights="ema_state_dict", ema_prefix=prefix,
                      reference_tables={p.name: digest(p) for p in (atom_refs, form_refs) if p}, **audit)
    if roles:
        provenance["reference_roles"] = roles
    return write_model(out, shape, weights, constants, provenance)


def add_checkpoint_args(parser):
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted local FAIR-Chem .pt file")
    parser.add_argument("--sha256", required=True, help="expected digest of the trusted checkpoint")
    parser.add_argument("--atom-refs", type=Path)
    parser.add_argument("--form-refs", type=Path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    add_checkpoint_args(parser)
    args = parser.parse_args()
    manifest = convert(args.checkpoint, args.sha256, args.model, args.out,
                       args.tiny, args.atom_refs, args.form_refs)
    print(json.dumps({k: manifest[k] for k in ("model", "sha256", "tasks")}))


if __name__ == "__main__":
    main()
