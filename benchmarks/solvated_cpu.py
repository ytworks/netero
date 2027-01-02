"""Short, single-core Reference comparison of the two solvated examples.

Use a Linux CPU-only environment. Each path runs once in its own process so
the official model and native Context never have to coexist in memory.
"""

import argparse
import csv
from functools import partial
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
from statistics import median, pstdev
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from .accuracy import compare, snapshot, validate_errors, verify_selection
from .manifest import load, sha, verify_model
from .runner import LIMITS, ase_potential, build_system, integrator_for, native_snapshot, set_state

WARMUP, STEPS, REPEATS = 2, 3, 3


def check_settings(cfg):
    if cfg.get("case") not in ("ligand", "complex") or not math.isfinite(cfg["fs"]) or cfg["fs"] <= 0:
        raise ValueError("Expected ligand or complex with a positive timestep")
    expected = dict(target="representative", actual_baseline=False, mm_backend="openmm",
                    task="omol", charge=0, spin=1, mlLongRange=False, seed=41,
                    inference="single_point", report_every=0)
    for key, value in expected.items():
        if cfg.get(key) != value or type(cfg[key]) is not type(value):
            raise ValueError(f"Expected {key}={value} for solvated CPU timing")
    if any(not cfg.get(key) for key in ("structure", "positions", "mm_xml")):
        raise ValueError("Require frozen PDB, positions and unsplit MM System")
    ml = cfg["ml_atoms"]
    if (len(ml) != 27 or len(set(ml)) != len(ml) or cfg.get("links_nm")
            or not cfg.get("removeConstraints", True)):
        raise ValueError("Expected the entire 27-atom ligand with no links or internal constraints")
    if cfg.get("integrator_backend", "openmm") != "openmm":
        raise ValueError("Reference timing requires the stock integrator")


def measure(sim, fs):
    start = time.perf_counter_ns()
    sim.step(WARMUP)
    warmup = (time.perf_counter_ns() - start) / 1e9
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        sim.step(STEPS)  # Reference is synchronous.
        samples.append(time.perf_counter_ns() - start)
    ms = [ns / (1e6 * STEPS) for ns in samples]
    typical = median(ms)
    return dict(warmup_s=warmup, samples_ns=samples, ms_step=typical, std_ms=pstdev(ms),
                min_ms=min(ms), max_ms=max(ms), ns_day=86.4 * fs / typical)


def _official(cfg, torch):
    from fairchem.core.units.mlip_unit import load_predict_unit

    # As in tools.uma.reference, leave immutable checkpoint pages file backed.
    original = torch.load

    def mapped(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path) == Path(cfg["checkpoint"]["path"]):
            kwargs["mmap"] = True
        return original(path, *args, **kwargs)

    with patch.object(torch, "load", mapped):
        return ase_potential(cfg, partial(load_predict_unit, device="cpu"))


def _worker(cfg, case, out, core):
    os.sched_setaffinity(0, {core})
    for key in ("OPENMM_CPU_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    with TemporaryDirectory() as empty:
        os.environ["OPENMM_PLUGIN_DIR"] = empty
        from tools.uma.checkpoint import cpu_torch

        torch = cpu_torch()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        _run(cfg, case, out, torch)


def _run(cfg, case, out, torch):
    import resource
    import numpy as np
    from openmm import app, Platform, unit
    from openmm_uma import MLPotential, UmaForce

    if Platform.getOpenMMVersion() != "8.6.1" or importlib.metadata.version("openmmml") != "1.9":
        raise RuntimeError("Require OpenMM 8.6.1 and OpenMM-ML 1.9")
    baseline = case == "A"
    print(f"{case}: initializing {cfg['model']} for {cfg['case']}", flush=True)
    start = time.perf_counter()
    if baseline:
        potential, options = _official(cfg, torch)
    else:
        potential = MLPotential("uma", checkpoint=cfg["converted"]["path"])
        options = dict(charge=cfg["charge"], spin=cfg["spin"], task=cfg["task"],
                       backend="custom", math_mode="fp32", graph=False)
    topology, system, positions, group, particles = build_system(cfg, baseline, potential, options)
    if not system.usesPeriodicBoundaryConditions() or particles != cfg["ml_atoms"]:
        raise ValueError("Expected periodic MM and no change to ligand particle order")
    verify_selection(system, group, particles, baseline)
    sim = app.Simulation(topology, system, integrator_for(cfg, "openmm"),
                         Platform.getPlatformByName("Reference"))
    ctx = sim.context
    # Reuse A's exact initial velocities. LangevinMiddle's half-step offset
    # can otherwise incorporate small differences in the initial forces.
    speed = unit.nanometer / unit.picosecond
    velocities = None
    if not baseline:
        with np.load(out / "snapshot-A.npz", allow_pickle=False) as a:
            velocities = a["velocities"] * speed
    set_state(sim, cfg, positions, velocities)
    init_s = time.perf_counter() - start
    print(f"{case}: initialization took {init_s:.3f} s", flush=True)

    start = time.perf_counter()
    initial = ctx.getState(getPositions=True, getVelocities=True)
    frame = dict(positions=initial.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                 velocities=initial.getVelocities(asNumpy=True).value_in_unit(speed),
                 cell=initial.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    initial_sha = hashlib.sha256(b"".join(x.tobytes() for x in frame.values())).hexdigest()
    measured = snapshot(ctx, group, particles)
    snapshot_s = time.perf_counter() - start
    np.savez(out / f"snapshot-{case}.npz", **frame, **measured)
    if baseline:
        errors = compare(measured, measured, measured)
    else:
        with np.load(out / "snapshot-A.npz", allow_pickle=False) as a:
            if not all(np.array_equal(value, a[key]) for key, value in frame.items()):
                raise ValueError("Different initial states")
            errors = compare(measured, a, a)
    checks = dict(case=case, mixed=True, math_mode="fp32", **errors)
    try:
        validate_errors(checks, json.loads(LIMITS.read_text()))
    except ValueError:
        (out / f"rejected-{case}.json").write_text(json.dumps(checks, indent=2))
        raise

    print(f"{case}: snapshot accepted, starting continuous MD", flush=True)
    timing = measure(sim, cfg["fs"])
    final = ctx.getState(getPositions=True, getVelocities=True)
    if (sim.currentStep != WARMUP + STEPS * REPEATS
            or not np.isfinite(final.getPositions(asNumpy=True).value_in_unit(unit.nanometer)).all()
            or not np.isfinite(final.getVelocities(asNumpy=True).value_in_unit(speed)).all()):
        raise RuntimeError("Incomplete or nonfinite Reference trajectory")
    force = None
    if not baseline:
        force, = (UmaForce.cast(f) for f in system.getForces() if UmaForce.isinstance(f))
    result = dict(atoms=system.getNumParticles(), constraints=system.getNumConstraints(),
                  peak_cpu_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  initial_sha256=initial_sha, errors=errors, init_s=init_s, snapshot_s=snapshot_s,
                  **native_snapshot(force, ctx), **timing)
    (out / f"{case}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def write_result(out, record, rows):
    cfg = record["settings"]
    a, b = rows["A"], rows["B"]
    if any(a[k] != b[k] for k in ("atoms", "constraints", "initial_sha256")):
        raise ValueError("Mismatched initial conditions")
    result = dict(platform="Reference", threads=1, case=cfg["case"], model=cfg["model"], source=cfg["source"],
                  target=cfg["target"], real_weights=cfg["real_weights"], actual_baseline=False,
                  conditions=record["conditions"], seed=cfg["seed"], fs=cfg["fs"], math_mode="fp32",
                  hashes={k: v["sha256"] for k, v in cfg.items() if isinstance(v, dict) and "sha256" in v},
                  limits_sha256=sha(LIMITS), atoms=a["atoms"], ml_atoms=len(cfg["ml_atoms"]),
                  warmup=WARMUP, steps=STEPS, repeats=REPEATS,
                  short_reason="Short consecutive CPU windows for full-width Reference MD",
                  timings=rows, ratios={"A/B": a["ms_step"] / b["ms_step"]}, errors=b["errors"],
                  passed=True)
    with (out / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "round", "steps", "elapsed_ns", "ms_step"))
        for case, row in rows.items():
            for i, ns in enumerate(row["samples_ns"]):
                writer.writerow((case, i, STEPS, ns, ns / (1e6 * STEPS)))
    with (out / "result.csv").open("w", newline="") as stream:
        keys = [k for k in a if k not in ("samples_ns", "errors")]
        writer = csv.writer(stream)
        writer.writerow(["case", *keys, *a["errors"]])
        for case, row in rows.items():
            writer.writerow([case, *(row[k] for k in keys), *(row["errors"][k] for k in a["errors"])])
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = load(args.manifest)
    cfg = record["settings"]
    check_settings(cfg)
    details = json.loads(Path(cfg["model_manifest"]["path"]).read_text())
    verify_model(cfg["converted"]["path"], details)
    if (details["provenance"]["kind"] not in ("synthetic", "checkpoint")
            or details["model"]["channels"] != 128 or details["model"]["model"] != cfg["model"]
            or details["provenance"]["checkpoint_sha256"] != cfg["checkpoint"]["sha256"]
            or details["sha256"] != cfg["converted"]["sha256"]):
        raise ValueError("Require paired full-width model and checkpoint")
    if not hasattr(os, "sched_setaffinity"):
        parser.error("Use the pinned Linux CPU reference environment")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    core = min(os.sched_getaffinity(0))
    cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    (out / "environment.json").write_text(json.dumps(dict(
        core=core, cpu=cpu, os=platform.platform(), python=sys.version,
        revision=os.getenv("GITHUB_SHA"), manifest_sha256=sha(args.manifest),
        packages={name: importlib.metadata.version(name) for name in
                  ("openmm", "openmmml", "openmm-uma", "ase", "torch", "numpy")}), indent=2) + "\n")
    rows = {}
    for case in ("A", "B"):
        worker = multiprocessing.get_context("spawn").Process(target=_worker, args=(cfg, case, out, core))
        worker.start()
        worker.join()
        if worker.exitcode != 0:
            raise RuntimeError(f"CPU path {case} failed with status {worker.exitcode}")
        rows[case] = json.loads((out / f"{case}.json").read_text())
    print(json.dumps(write_result(out, record, rows), indent=2))


if __name__ == "__main__":
    main()
