"""Isolated single-GPU trials and profile runs. No compute import before the gate."""

import argparse
import csv
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import shlex
import subprocess
import sys
import threading
import time

from .manifest import load, sha
from .report import EDGE_CHECKPOINTING, GEOMETRY_POLICIES, check_geometry_limit, write
from .accuracy import choose_group, verify_selection, snapshot, compare, validate_errors
from tools.approval import require_gpu

ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / "acceptance.json"


def authorize():
    if Path(os.environ.get("NETERO_REVIEWED_TREE", ".")).resolve() != ROOT:
        raise RuntimeError("Run the benchmark from the reviewed checkout")
    require_gpu()


def check_timing_options():
    if os.environ.get("NETERO_SEPARATE_BIAS", "0") != "0":
        raise ValueError("NETERO_SEPARATE_BIAS is a test override. Disable it before timing.")
    if os.environ.get("NETERO_OZAKI_FORCE", "0") != "0":
        raise ValueError("NETERO_OZAKI_FORCE is a test override. Disable it before timing.")
    if "NETERO_OZAKI" in os.environ:
        raise ValueError("NETERO_OZAKI is obsolete; use explicit --math-mode ozaki instead.")


def counter_delta(before, after, require_cupo, require_graph):
    delta = {key: after[key] - value for key, value in before.items()}
    if require_cupo and delta["evaluations"] <= 0:
        raise ValueError("No cuPotential evaluations during steady timing")
    if require_graph and (delta["replays"] <= 0 or delta["captures"]):
        raise ValueError("UMA graph was inactive or unstable during steady timing")
    return delta


def checkpoint_policy(baseline, mode, geometry_cache_mib=256):
    if baseline:
        return dict(geometry_policy=None, geometry_cache_mib=None)
    check_geometry_limit(geometry_cache_mib)
    if mode not in GEOMETRY_POLICIES:
        raise ValueError("NETERO_RECOMPUTE must be 0 or 1")
    return dict(geometry_policy=GEOMETRY_POLICIES[mode], geometry_cache_mib=geometry_cache_mib)


def native_snapshot(force, context):
    """Outside the timer, before another energy request can change the last evaluation."""
    return dict(
        edges=force.getEdgeCount(context) if force else None,
        edge_checkpointing=force.getEdgeCheckpointing(context) if force else None,
        gemm_plan=force.getGemmPlanSummary(context) if force else None,
        captures=force.getGraphCaptures(context) if force else 0,
        replays=force.getGraphReplays(context) if force else 0,
        recaptures=force.getGraphRecaptures(context) if force else 0,
        fallback_plans=force.getFallbackCount(context) if force else None,
        separate_bias_plans=force.getSeparateBiasCount(context) if force else None,
        geometry_cache_bytes=force.getGeometryCacheBytes(context) if force else None,
        geometry_cached_chunks=force.getGeometryCachedChunks(context) if force else None,
        geometry_builds=force.getGeometryBuildCount(context) if force else None,
        geometry_reuses=force.getGeometryReuseCount(context) if force else None,
    )


def hardware():
    authorize()
    fields = "name,uuid,memory.total,driver_version,clocks.sm,clocks.mem,power.limit,compute_cap"
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"], text=True
    )
    rows = list(csv.reader(io.StringIO(raw), skipinitialspace=True))
    if len(rows) != 1 or "RTX PRO 6000 Blackwell" not in rows[0][0] or rows[0][-1] != "12.0":
        raise RuntimeError("Reserve exactly one visible RTX PRO 6000 Blackwell")
    return dict(zip(fields.split(","), rows[0]))


def environment(hw):
    deps = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    return dict(
        hardware=hw,
        python=sys.version,
        os=platform.platform(),
        packages=deps,
        command=shlex.join(sys.argv),
        revision=os.environ["NETERO_REVIEWED_SHA"],
        limits_sha256=sha(LIMITS),
    )


def live_calculator(cls, *args, **kwargs):
    """Keep benchmark callbacks live without an extra copy of all model tensors."""
    class LiveCalculator(cls):
        def __reduce_ex__(self, protocol):
            # OpenMM eagerly tries to pickle a PythonForce for XML output.
            # This benchmark saves states, never the PythonForce itself.
            raise TypeError("The benchmark calculator is local to this process")

    return LiveCalculator(*args, **kwargs)


def ase_potential(cfg, load_model):
    """Use the same official model, reference tables and ASE adapter on either platform."""
    import yaml
    from fairchem.core import FAIRChemCalculator
    from openmmml import MLPotential as Registered

    def ref(key):
        return yaml.safe_load(Path(cfg[key]["path"]).read_text()) if cfg.get(key) else None

    form = ref("form_refs")
    model = load_model(
        cfg["checkpoint"]["path"],
        workers=1,
        inference_settings=cfg["inference"],
        seed=cfg["seed"],
        atom_refs=ref("atom_refs"),
        form_elem_refs=form["refs"] if form else None,
    )
    if model.inference_settings.tf32:
        raise ValueError("Unexpected lower precision in the source model")
    info = dict(charge=cfg["charge"], spin=cfg["spin"])
    calculator = live_calculator(FAIRChemCalculator, model, task_name=cfg["task"])
    return Registered("ase"), dict(calculator=calculator, info=info)


def build_system(cfg, baseline, potential, options):
    """Build the common stock system before any optional MM replacement."""
    from openmm import app, unit, XmlSerializer
    from examples.simulation import water_input
    import numpy as np

    ml = cfg["ml_atoms"]
    if cfg.get("structure"):
        pdb = app.PDBFile(cfg["structure"]["path"])
        topology, positions = pdb.topology, pdb.positions
        mm = XmlSerializer.deserialize(Path(cfg["mm_xml"]["path"]).read_text()) if ml else None
    else:
        topology, mm, positions = water_input(bool(ml))
    if cfg.get("positions"):
        positions = np.load(cfg["positions"]["path"], allow_pickle=False) * unit.angstrom
    if ml:
        if mm.usesPeriodicBoundaryConditions():
            topology.setPeriodicBoxVectors(mm.getDefaultPeriodicBoxVectors())
        elif topology.getPeriodicBoxVectors() is not None:
            raise ValueError("Periodic topology supplied with nonperiodic MM")
    group = None
    if ml:
        group = choose_group(mm.getForces())
        options.update(
            forceGroup=group,
            mlLongRange=cfg["mlLongRange"],
            returnInfo=True,
            removeConstraints=cfg.get("removeConstraints", True),
            linkAtomDistances=[(i, j, d * unit.nanometer) for i, j, d in cfg.get("links_nm", [])],
        )
        if baseline:
            from openmm_uma.api import split_with_virtual_sites

            split = split_with_virtual_sites(potential, topology, mm, ml, **options)
        else:
            split = potential.createMixedSystem(topology, mm, ml, **options)
        topology, system = split["topology"], split["system"]
        original = set(split["oldToNew"])
        particles = [split["oldToNew"][i] for i in ml]
        particles.extend(i for i in range(system.getNumParticles()) if i not in original)
        if baseline and cfg["mlLongRange"] and len(split["oldToNew"]) < system.getNumParticles():
            from openmm_uma.ml import fix_link_pme

            fix_link_pme(system)
        xyz = np.zeros((system.getNumParticles(), 3))
        xyz[split["oldToNew"]] = positions.value_in_unit(unit.nanometer)
        positions = xyz * unit.nanometer
    else:
        system = potential.createSystem(topology, removeCMMotion=True, **options)
        particles = list(range(system.getNumParticles()))
    return topology, system, positions, group, particles


def integrator_for(cfg, backend):
    if backend != "openmm":
        authorize()
    from openmm import unit
    from openmm_uma import create_integrator

    integrator = create_integrator(
        cfg["temperature_K"] * unit.kelvin,
        cfg["friction_ps"] / unit.picosecond,
        cfg["fs"] * unit.femtosecond,
        backend=backend,
        seed=cfg["seed"],
        constraint_tolerance=cfg["constraint_tolerance"],
    )
    if integrator.getIntegrationForceGroups() & 0xffffffff != 0xffffffff:
        raise ValueError("Benchmark integration must evaluate all force groups every step")
    return integrator


def set_state(sim, cfg, positions, velocities=None):
    from openmm import unit

    sim.context.setPositions(positions)
    sim.context.computeVirtualSites()
    if velocities is None:
        sim.context.setVelocitiesToTemperature(cfg["temperature_K"] * unit.kelvin, cfg["seed"])
    else:
        sim.context.setVelocities(velocities)


def simulation(cfg, case, args):
    authorize()
    if importlib.metadata.version("openmmml") != "1.9":
        raise ValueError("OpenMM-ML 1.9 required")
    from openmm import app, Platform
    from openmm_uma import MLPotential
    from openmm_uma.cupotential import apply_cupotential

    ml = cfg["ml_atoms"]
    baseline = case in ("A", "S")
    if baseline:
        from functools import partial
        from tools.uma.checkpoint import verify_reference_source

        verify_reference_source()
        import torch
        from fairchem.core.units.mlip_unit import load_predict_unit

        torch.set_float32_matmul_precision("highest")
        potential, options = ase_potential(cfg, partial(load_predict_unit, device="cuda"))
    else:
        from openmm_uma import load_cuda_plugin

        load_cuda_plugin()
        potential = MLPotential("uma", checkpoint=cfg["converted"]["path"])
        options = dict(
            charge=cfg["charge"], spin=cfg["spin"], task=cfg["task"], backend=args.backend, graph=args.graph,
            math_mode=args.math_mode, chunk_size=args.chunk_size,
            geometry_cache_mib=args.geometry_cache_mib,
        )
    topology, system, positions, group, particles = build_system(cfg, baseline, potential, options)
    use_cupo = bool(ml) and (
        case in ("C", "D") or (case in ("A", "B") and cfg["mm_backend"] == "cupotential")
    )
    if use_cupo:
        apply_cupotential(system)
    if ml:
        verify_selection(system, group, particles, baseline)
    integrator = integrator_for(cfg, "cupotential" if case == "D" else cfg.get("integrator_backend", "openmm"))
    sim = app.Simulation(
        topology,
        system,
        integrator,
        Platform.getPlatformByName("CUDA"),
        {"DeviceIndex": "0", "Precision": cfg["precision"]},
    )
    set_state(sim, cfg, positions)
    if cfg["report_every"]:
        sim.reporters.append(
            app.StateDataReporter(
                str(args.out / f"trajectory-{case}-{args.index}.csv"),
                cfg["report_every"],
                step=True,
                potentialEnergy=True,
                temperature=True,
            )
        )
    return sim, use_cupo, group, particles


def trial(cfg, case, args, hw):
    authorize()
    check_timing_options()
    baseline = case in ("A", "S")
    policy = checkpoint_policy(baseline, os.environ.get("NETERO_RECOMPUTE", "0"), args.geometry_cache_mib)
    import numpy as np
    import openmm as mm
    from openmm import unit

    if mm.Platform.getOpenMMVersion() != "8.6.1":
        raise ValueError("Use the pinned OpenMM ABI")
    started = time.perf_counter()
    sim, cupo, group, particles = simulation(cfg, case, args)
    initialization = time.perf_counter() - started
    context = sim.context
    kj = unit.kilojoules_per_mole
    measured = snapshot(context, group, particles)
    stock_case = "S" if cfg["mm_backend"] == "cupotential" else "A"
    ref = args.out / "snapshot.npz"
    stock = args.out / "stock.npz" if stock_case == "S" else ref
    if case == stock_case and not stock.exists():
        np.savez(stock, **measured)
    if case == "A" and not ref.exists():
        np.savez(ref, **measured)
    # S is the same official model with stock MM, measured before A if A
    # uses cuPotential. Its first ML reference is then its own stock result.
    if case == "S" and not ref.exists():
        ref = stock
    if not ref.exists() or not stock.exists():
        raise RuntimeError("Capture the stock and baseline snapshots first")
    with np.load(ref, allow_pickle=False) as a, np.load(stock, allow_pickle=False) as std:
        errors = compare(measured, a, std)
    checks = dict(
        case=case,
        mixed=bool(cfg["ml_atoms"]), ml_group=measured["ml_group"], mm_reference=stock_case,
        math_mode="fp32" if baseline else args.math_mode,
        chunk_size=None if baseline else args.chunk_size,
        backend=cfg["inference"] if baseline else args.backend, **errors,
    )
    try:
        eligible = validate_errors(checks, json.loads(LIMITS.read_text()))
    except ValueError:
        (args.out / f"rejected-{case}-{args.index}.json").write_text(json.dumps(checks))
        raise
    force = None
    if not baseline:
        from openmm_uma import UmaForce

        force = next(UmaForce.cast(f) for f in sim.system.getForces() if UmaForce.isinstance(f))
        if (force.getBackend(), force.getMathMode(), force.getChunkSize(), force.getUseGraph(),
            force.getGeometryCacheMiB()) != (
            args.backend, args.math_mode, args.chunk_size, args.graph, args.geometry_cache_mib
        ):
            raise RuntimeError("Wrong native inference settings")
    start = time.perf_counter()
    sim.step(cfg["warmup"])
    warmup = time.perf_counter() - start
    if force and args.graph and force.getGraphReplays(context) == 0:
        raise RuntimeError("No graph replays after warmup")
    if force and args.graph:
        previous = force.getGraphCaptures(context)
        sim.step(16)
        if previous != force.getGraphCaptures(context):
            raise RuntimeError("Graph not stable. Increase warmup for every path.")
    else:
        sim.step(16)

    def sync():
        # OpenMM uses its own driver context. A process-wide runtime call
        # could synchronize a different context. Use exactly one boundary
        # read on this Context, including the final read in every timing.
        context.getState(getPositions=True)

    def counters():
        result = dict(
            captures=force.getGraphCaptures(context) if force else 0,
            replays=force.getGraphReplays(context) if force else 0,
            host_syncs=force.getHostSyncCount(context) if force else 0,
            evaluations=0,
        )
        if cupo:
            from openmm_uma.cupotential import runtime_report

            result["evaluations"] = sum(
                row.get("evaluations", 0) for row in runtime_report(context)["forces"]
            )
        return result

    initial = counters()
    # Sample the whole dedicated device independently. Never synchronize inside step().
    import pynvml as nv

    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByUUID(hw["uuid"])
    stop = threading.Event()
    samples = []

    def poll():
        while not stop.is_set():
            samples.append(nv.nvmlDeviceGetMemoryInfo(handle).used)
            stop.wait(0.02)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        sync()
        if args.profile:
            import nvtx

            nvtx.push_range("steady")
        before = time.perf_counter_ns()
        sim.step(cfg["steps"])
        sync()
        elapsed = time.perf_counter_ns() - before
        if args.profile:
            nvtx.pop_range()
        samples.append(nv.nvmlDeviceGetMemoryInfo(handle).used)
    finally:
        stop.set()
        thread.join()
        nv.nvmlShutdown()
    delta = counter_delta(initial, counters(), cupo, force is not None and args.graph)
    diagnostics = native_snapshot(force, context)
    report = {}
    if cupo:
        from openmm_uma.cupotential import runtime_report

        report = runtime_report(context)
        report["conversion"] = sim.system.cupotential_report
    final = context.getState(getEnergy=True)
    if not math.isfinite(final.getPotentialEnergy().value_in_unit(kj)):
        raise RuntimeError("Nonfinite trajectory")
    return dict(
        round=args.index,
        model=cfg["model"],
        weights=cfg["checkpoint"]["sha256"],
        revision=os.environ["NETERO_REVIEWED_SHA"],
        gpu_uuid=hw["uuid"],
        fs=cfg["fs"],
        precision=cfg["precision"],
        warmup=cfg["warmup"] + 16,
        steps=cfg["steps"],
        target=cfg["target"],
        actual_baseline=cfg["actual_baseline"],
        real_weights=cfg["real_weights"],
        graph=args.graph if force else None,
        search=os.environ.get("NETERO_SEARCH", "auto"),
        **policy,
        atoms=sim.system.getNumParticles(),
        ml_atoms=len(particles),
        **diagnostics,
        mm_evaluations=delta["evaluations"],
        steady_counters=delta,
        integrator=type(sim.integrator).__name__,
        mm_report=report,
        init_s=initialization,
        warmup_s=warmup,
        peak_mib=max(samples) / 2**20,
        ms_step=elapsed / 1e6 / cfg["steps"],
        elapsed_ns=elapsed,
        passed=eligible,
        equivalent=case != "D" or cfg.get("d_equivalent", False),
        **checks,
    )


def main():
    authorize()
    check_timing_options()
    p = argparse.ArgumentParser()
    p.add_argument("--qualification", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=("custom", "cublaslt", "cutlass"), default="cublaslt")
    p.add_argument("--math-mode", choices=("fp32", "tf32", "ozaki"), default="fp32")
    p.add_argument("--chunk-size", type=int, choices=(512, 1024, 2048, 4096), default=4096)
    p.add_argument("--geometry-cache-mib", type=int, default=256)
    p.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--profile", choices=("nsys", "ncu"))
    p.add_argument("--trial", choices=tuple("ABCDS"))
    p.add_argument("--index", type=int)
    args = p.parse_args()
    check_geometry_limit(args.geometry_cache_mib)
    if args.math_mode != "fp32" and args.backend != "cublaslt":
        p.error(f"{args.math_mode.upper()} reference timing requires --backend cublaslt")
    record = load(args.manifest)
    cfg = record["settings"]
    hw = hardware()
    from .validation import qualified

    qualified(args.qualification, cfg, hw)
    if args.trial:
        row = trial(cfg, args.trial, args, hw)
        row["conditions"] = record["conditions"]
        (args.out / f"{args.trial}-{args.index}.json").write_text(
            json.dumps(row, allow_nan=False) + "\n"
        )
        return
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "environment.json").write_text(json.dumps(environment(hw), indent=2))
    (args.out / "manifest.json").write_text(json.dumps(record, indent=2))
    cases = ["A", "B"]
    if cfg["ml_atoms"]:
        cases.extend(["C", "D"])
        if cfg["mm_backend"] == "cupotential":
            cases.insert(0, "S")
    rng = random.Random(cfg["seed"])
    # Independent processes isolate allocators and ensure no replica overlap.
    for i in range(1 if args.profile else cfg["repeats"]):
        if i:
            rng.shuffle(cases)
        for case in cases:
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.runner",
                "--manifest",
                str(args.manifest),
                "--qualification",
                str(args.qualification),
                "--out",
                str(args.out),
                "--backend",
                args.backend,
                "--math-mode",
                args.math_mode,
                "--chunk-size",
                str(args.chunk_size),
                "--geometry-cache-mib",
                str(args.geometry_cache_mib),
                "--trial",
                case,
                "--index",
                str(i),
            ]
            if not args.graph:
                cmd.append("--no-graph")
            if args.profile:
                cmd.extend(["--profile", args.profile])
                prefix = (
                    [
                        "nsys",
                        "profile",
                        "-t",
                        "cuda,nvtx,osrt",
                        "--cuda-graph-trace=node",
                    ]
                    if args.profile == "nsys"
                    else [
                        "ncu",
                        "--nvtx",
                        "--nvtx-include",
                        "steady/",
                        "--set",
                        "full",
                        "--launch-count",
                        "50",
                    ]
                )
                cmd = prefix + ["-o", str(args.out / case)] + cmd
            subprocess.run(cmd, check=True)
            if args.profile == "nsys":
                subprocess.run(
                    [
                        "nsys",
                        "export",
                        "--type",
                        "sqlite",
                        "--output",
                        str(args.out / f"{case}.sqlite"),
                        str(args.out / f"{case}.nsys-rep"),
                    ],
                    check=True,
                )
            row = json.loads((args.out / f"{case}-{i}.json").read_text())
            if row["conditions"] != record["conditions"] or row["gpu_uuid"] != hw["uuid"]:
                raise RuntimeError("Environment changed")
            with (args.out / ("profiles.jsonl" if args.profile else "samples.jsonl")).open("a") as out:
                print(json.dumps(row), file=out)
    if not args.profile:
        print(json.dumps(write(args.out), indent=2))


if __name__ == "__main__":
    main()
