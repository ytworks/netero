"""Compare an independent archived FAIR-Chem CPU prediction to native C++ traces."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import check_reference_roles
from .lower import MEDIUM, SHAPES, SOURCE, TASKS, digest, layer_names
from .reference import load_system


def metrics(actual, expected, limits):
    energy = abs(float(actual["energy"]) - float(expected["energy"]))
    target = np.asarray(expected["forces"], np.float64).reshape(-1, 3)
    diff = np.asarray(actual["forces"], np.float64).reshape(target.shape) - target
    errors = dict(energy_abs_ev=energy, energy_per_atom_ev=energy / len(target),
                  force_rmse_ev_A=float(np.sqrt(np.mean(diff**2))),
                  force_max_ev_A=float(np.max(np.abs(diff))))
    return errors, all(val <= limits[name] for name, val in errors.items())


def check_edges(trace, reference):
    path = trace / "edges.tsv"
    if not path.is_file():
        raise ValueError("missing edge trace")
    actual = np.loadtxt(path, ndmin=2) if path.stat().st_size else np.empty((0, 5))
    expected = np.column_stack([reference["edge_index"], reference["edge_vec"]])
    if actual.shape != expected.shape:
        raise ValueError(f"edge count {len(actual)} != {len(expected)}")
    # Match repeated periodic images by endpoints and displacement, independent
    # of sorting. Use each image once, including repeated atom pairs.
    remaining = {}
    for src, dst, *vec in expected:
        remaining.setdefault((src, dst), []).append(vec)
    for src, dst, *vec in actual:
        candidates = remaining.get((src, dst), [])
        for i, other in enumerate(candidates):
            if np.allclose(vec, other, atol=2e-5, rtol=1e-6):
                candidates.pop(i)
                break
        else:
            raise ValueError(f"unmatched edge {src} -> {dst} displacement {vec}")


def compare(exe, model, reference, limits):
    meta = json.loads(str(reference["metadata"]))
    frame = meta["frame"]
    system, xyz, cell = load_system(frame)
    manifest = json.loads(Path(str(model) + ".json").read_text())
    if (manifest["sha256"] != digest(model) or manifest["source"] != meta["source"] or
            meta["source"] != SOURCE or manifest["provenance"]["checkpoint_sha256"] != meta["checkpoint_sha256"]
            or manifest["provenance"]["reference_tables"] != meta["tables"]):
        raise ValueError("model/reference/manifest version mismatch")
    check_reference_roles(manifest["provenance"], meta.get("reference_roles"))
    family = manifest["model"]["model"]
    system.validate(family)
    outputs = layer_names(SHAPES[family])
    if (manifest["format"] != "NETUMA02" or outputs != manifest["outputs"]
            or tuple(manifest["tasks"]) != TASKS[family]):
        raise ValueError("invalid model format or incomplete layer/task catalog")
    isolated = len(system.z) == 1 and cell is None and family == MEDIUM
    with TemporaryDirectory() as tmp:
        trace = Path(tmp)
        data = xyz.flatten() if cell is None else np.concatenate((xyz.flatten(), cell.flatten()))
        run = subprocess.run([str(exe), str(model), ",".join(map(str, system.z)), system.task,
                              str(system.charge), str(system.spin), tmp], check=True, capture_output=True,
                             input=" ".join(map(str, data)) + "\n", text=True)
        actual = json.loads(run.stdout)
        if not isolated:
            check_edges(trace, reference)
        errors, ok = metrics(actual, reference, limits)
        layer_errors = {}
        for name in (() if isolated else outputs):
            expected = reference[name]
            values = np.fromfile(trace / f"{name}.f32", "<f4").reshape(expected.shape)
            layer_errors[name] = float(np.max(np.abs(values - expected)))
            ok &= bool(np.allclose(values, expected, atol=limits["layer_atol"], rtol=limits["layer_rtol"]))
    return dict(model=manifest["model"]["model"], kind=manifest["provenance"]["kind"],
                checkpoint_sha256=meta["checkpoint_sha256"], seed=meta["seed"], mode=meta["mode"],
                system=frame, native_sha256=manifest["sha256"], errors=errors,
                layer_max_abs=layer_errors, passed=ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="converted .numa file")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=Path("build/core/tests/native/uma_eval"))
    parser.add_argument("--limits", type=Path, default=Path("acceptance.json"))
    args = parser.parse_args()
    limits = json.loads(args.limits.read_text())
    with np.load(args.reference, allow_pickle=False) as ref:
        summary = compare(args.exe, args.model, ref, limits)
    print(json.dumps(summary, indent=2, allow_nan=False))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
