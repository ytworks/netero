"""Run the official unmerged FAIR-Chem model on CPU and archive layer outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import reference_table_roles
from .checkpoint import cpu_torch
from .convert import add_checkpoint_args, verify
from .lower import SOURCE, System, digest


def load_system(frame):
    task = frame.get("task", "omol")
    s = System(tuple(frame["z"]), task, frame.get("charge", 0), frame.get("spin", int(task == "omol")))
    xyz = np.asarray(frame["positions"], np.float64)
    cell = np.asarray(frame["cell"], np.float64) if frame.get("cell") is not None else None
    if xyz.shape != (len(s.z), 3) or not np.isfinite(xyz).all():
        raise ValueError("expected one finite xyz row per atom in angstroms")
    if cell is not None and (cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.det(cell) <= 0):
        raise ValueError("expected a right-handed, nonsingular periodic cell in angstroms")
    return s, xyz, cell


def capture(checkpoint, sha256, frame, out, *, seed=41, fp64=False, atom_refs=None, form_refs=None):
    verify(checkpoint, sha256)
    roles = reference_table_roles(atom_refs, form_refs)
    system, xyz, cell = load_system(frame)
    torch = cpu_torch()
    import yaml
    from ase import Atoms
    from ase.calculators.calculator import all_changes
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.models.uma import escn_md
    from fairchem.core.units.mlip_unit import load_predict_unit

    mode = "single_point_fp64" if fp64 else "single_point"
    atoms = Atoms(numbers=system.z, positions=xyz, cell=cell, pbc=cell is not None,
                  info={"charge": system.charge, "spin": system.spin})
    # The official loader constructs a second copy for its EMA-vs-training
    # model. Leave immutable source tensors file-backed for large checkpoints.
    original_load = torch.load

    def file_backed(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path) == Path(checkpoint):
            kwargs["mmap"] = True
        return original_load(path, *args, **kwargs)

    with patch.object(torch, "load", file_backed):
        unit = load_predict_unit(
            str(checkpoint), inference_settings=mode, device="cpu", workers=1, seed=seed,
            atom_refs=yaml.safe_load(atom_refs.read_text()) if atom_refs else None,
            form_elem_refs=yaml.safe_load(form_refs.read_text())["refs"] if form_refs else None,
        )
    settings = unit.inference_settings
    if settings.merge_mole or settings.nitro or settings.compile or settings.tf32:
        raise ValueError("expected the unmerged CPU eager reference")
    calc = FAIRChemCalculator(unit, task_name=system.task)
    native = unit.model.module
    backbone = native.backbone
    values = {}
    hooks = []

    def record(name, x):
        values[name] = x.detach().cpu().numpy().copy()

    def trace(name, module):
        hooks.append(module.register_forward_hook(lambda m, ins, v: record(name, v)))

    trace("edge_degree_embedding", backbone.edge_degree_embedding)
    for i, block in enumerate(backbone.blocks):
        trace(f"blocks.{i}", block)
    trace("norm", backbone.norm)
    trace("energy_block", native.output_heads["energyandforcehead"].head.energy_block)
    generate = escn_md.generate_graph

    def traced_graph(*args, **kwargs):
        graph = generate(*args, **kwargs)
        record("edge_index", graph["edge_index"].T)
        record("edge_vec", graph["edge_distance_vec"])
        return graph

    try:
        with patch.object(escn_md, "generate_graph", traced_graph):
            calc.calculate(atoms, properties=["energy", "forces"], system_changes=all_changes)
    finally:
        for hook in hooks:
            hook.remove()
    values.update(energy=calc.results["energy"], forces=calc.results["forces"])
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError("nonfinite reference output")
    metadata = dict(frame=frame, checkpoint_sha256=sha256, source=SOURCE, seed=seed, mode=mode,
                    torch_version=torch.__version__, device="cpu", energy_unit="eV", force_unit="eV/A",
                    tables={p.name: digest(p) for p in (atom_refs, form_refs) if p})
    if roles:
        metadata["reference_roles"] = roles
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(out, metadata=json.dumps(metadata, allow_nan=False), **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_checkpoint_args(parser)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--fp64", action="store_true")
    args = parser.parse_args()
    capture(args.checkpoint, args.sha256, json.loads(args.system.read_text()), args.out,
            seed=args.seed, fp64=args.fp64, atom_refs=args.atom_refs, form_refs=args.form_refs)


if __name__ == "__main__":
    main()
