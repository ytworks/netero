"""Construct an actual FAIR-Chem inference checkpoint with deterministic test parameters."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import replace
from importlib.machinery import PathFinder
from importlib.metadata import distribution, version
from importlib.util import find_spec
from pathlib import Path

from .fixture import RandomWeights
from .lower import SHAPES, SMALL, SOURCE, TASKS, digest


SOURCE_DIGEST = "de602876f0ab739047ee3c2d3806bb1b20f7182221e97200bfad27325456ef83"
TORCH_VERSION = "2.13.0+cpu"


def verify_reference_source():
    # Looking up a dotted name via importlib.util can execute its parent. FAIR-Chem
    # uses a namespace package, so resolve core without executing either module.
    package = find_spec("fairchem")
    if not package or package.origin is not None or not package.submodule_search_locations:
        raise RuntimeError(f"expected the FAIR-Chem source namespace from {SOURCE}")
    core = PathFinder.find_spec("fairchem.core", package.submodule_search_locations)
    if not core or not core.origin:
        raise RuntimeError(f"missing FAIR-Chem core from {SOURCE}")
    root = Path(core.origin).resolve().parent
    basis = root / "models/uma/Jd.pt"
    if not basis.is_file():
        raise RuntimeError("missing FAIR-Chem Wigner basis")
    aggregate = hashlib.sha256()
    for path in sorted([*root.rglob("*.py"), basis]):
        aggregate.update(f"{path.relative_to(root).as_posix()} {digest(path)}\n".encode())
    if aggregate.hexdigest() != SOURCE_DIGEST:
        raise RuntimeError(f"FAIR-Chem source or basis does not match {SOURCE}")


def cpu_torch():
    # Check wheel metadata before any imports of torch, ASE, or FAIR-Chem.
    # Only use the Linux CPU wheel in a process without accelerator passthrough.
    if version("torch") != TORCH_VERSION:
        raise RuntimeError(f"CPU references require the PyTorch {TORCH_VERSION} wheel")
    verify_reference_source()
    package = find_spec("torch")
    installed = distribution("torch").locate_file("torch/__init__.py")
    if not package or not package.origin or Path(package.origin).resolve() != Path(installed).resolve():
        raise RuntimeError("expected torch from the pinned CPU distribution")
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", CURRRENT_DEVICE_TYPE="cpu",
                      HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    import torch
    # Keep dependencies on their CPU branch without querying driver availability.
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0

    torch.set_float32_matmul_precision("highest")
    return torch


def synthetic_config(shape):
    """Build the two documented backbone variants with synthetic task constants."""
    mapping = {t: t for t in TASKS[shape.model]}
    backbone = dict(model="fairchem.core.models.uma.escn_moe.eSCNMDMoeBackbone",
                    num_experts=shape.experts, max_num_elements=100, lmax=shape.degree,
                    mmax=2, cutoff=6., max_neighbors=300, num_layers=shape.layers,
                    num_distance_basis=shape.basis, distance_function="gaussian",
                    regress_forces=True, direct_forces=False, regress_stress=True,
                    hidden_channels=shape.channels, sphere_channels=shape.channels,
                    edge_channels=shape.channels, norm_type="rms_norm_sh", act_type="gate",
                    ff_type="spectral", chg_spin_emb_type="rand_emb", use_composition_embedding=True,
                    moe_layer_type="pytorch", dataset_mapping=mapping)
    head = dict(head_cls="fairchem.core.models.uma.escn_md.MLP_EFS_Head",
                head_kwargs=dict(wrap_property=False))
    config = dict(_target_="fairchem.core.models.base.HydraModel",
                  pass_through_head_outputs=True, backbone=backbone,
                  heads=dict(energyandforcehead=head))
    if shape.model == SMALL:
        config.update(model_id="UMA-S-1.2.1", supports_single_atoms=True)
        backbone["charge_balanced_channels"] = list(shape.charge_channels)
        head.update(module="fairchem.core.models.uma.escn_moe.DatasetSpecificMoEWrapper",
                    dataset_mapping=mapping)
    else:
        backbone["model_version"] = 1.1
        head.update(module="fairchem.core.models.uma.escn_moe.DatasetSpecificSingleHeadWrapper",
                    dataset_names=list(mapping))
    return config


def synthetic_tasks(model):
    tasks = []
    for task in TASKS[model]:
        for prop in ("energy", "forces"):
            energy = prop == "energy"
            refs = dict(_target_="fairchem.core.modules.normalization.element_references.ElementReferences",
                        element_references=dict(_target_="torch.DoubleTensor",
                                                _args_=[[0.1*z for z in range(100)]]))
            tasks.append(dict(_target_="fairchem.core.units.mlip_unit.mlip_unit.Task",
                              name=f"{task}_{prop}", property=prop, datasets=[task],
                              level="system" if energy else "atom", loss_fn=None,
                              normalizer=dict(_target_="fairchem.core.modules.normalization.normalizer.Normalizer",
                                              mean=0., rmsd=1.342),
                              out_spec=dict(dim=[1] if energy else [3], dtype="float32"),
                              element_references=refs if energy else None))
    return tasks


def make_checkpoint(path, model, seed=41, tiny=False):
    torch = cpu_torch()
    import hydra
    from fairchem.core.units.mlip_unit.api.inference import MLIPInferenceCheckpoint

    shape = SHAPES[model]
    if tiny:
        shape = replace(shape, channels=8, experts=4, basis=8)
    config = synthetic_config(shape)
    module = hydra.utils.instantiate(dict(config, model_id=config.get("model_id", "UMA-1.1")))
    state = module.state_dict()
    source = RandomWeights(seed)
    # Chunk across tensors. In particular, never create a second UMA-M model.
    for name, tensor in state.items():
        if not name.startswith("backbone.Jd_"):
            tensor.copy_(torch.from_numpy(source.read(name, tuple(tensor.shape))))
    ema = {"module." + key: value for key, value in state.items()}
    ema["n_averaged"] = torch.tensor(1)
    checkpoint = MLIPInferenceCheckpoint(config, state, ema, synthetic_tasks(model))
    checkpoint.netero_synthetic_seed = seed
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(checkpoint, path)
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SHAPES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    print(make_checkpoint(args.out, args.model, args.seed, args.tiny), args.out)


if __name__ == "__main__":
    main()
