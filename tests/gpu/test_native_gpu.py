"""Approved-only tests. Collection must not import or interrogate a platform."""

import itertools
import json
from math import isqrt
import os
from pathlib import Path
from types import SimpleNamespace


def pytest_generate_tests(metafunc):
    cases = {
        "test_backend_graph": ("precision,backend", list(itertools.product(
            ("single", "mixed"), ("custom", "cublaslt", "cutlass")))),
        "test_separate_bias": ("math_mode", ["fp32", "tf32"]),
        "test_invalid_coordinates_recover": ("graph", [False, True]),
        "test_chunk_boundary": ("chunk_size", [512, 1024, 2048, 4096]),
        "test_atom_reordering": ("precision", ["single", "mixed"]),
        "test_capacity_and_neighbors": ("search", ["pairs", "cells"]),
        "test_partial_and_rollback": ("selection", ["noncontiguous", "link"]),
        "test_dynamics": ("ensemble", ["NVE", "NVT", "NPT"]),
    }
    if metafunc.function.__name__ in cases:
        metafunc.parametrize(*cases[metafunc.function.__name__])


def _approved():
    from tools.approval import require_gpu
    require_gpu()
    from openmm_uma import MLPotential, UmaForce, load_cuda_plugin
    load_cuda_plugin()
    import numpy as np
    import openmm as mm
    from openmm import app, unit
    from examples.simulation import water_input, ML_ATOMS

    path = Path(os.environ["NETERO_GPU_FIXTURE"]).resolve(strict=True)
    limits = json.loads((Path(__file__).resolve().parents[2] / "acceptance.json").read_text())
    return SimpleNamespace(np=np, mm=mm, app=app, unit=unit, force=UmaForce,
                           potential=MLPotential("uma", checkpoint=path), water=water_input,
                           ml=ML_ATOMS, limits=limits)


def _build(env, *, mixed=False, graph=True, backend="cublaslt", link=False, box=None,
           math_mode="fp32", chunk_size=4096):
    top, system, pos = env.water(mixed)
    if box is not None:
        top.setPeriodicBoxVectors(tuple(env.mm.Vec3(*v) for v in box))
        if mixed:
            system.setDefaultPeriodicBoxVectors(*top.getPeriodicBoxVectors())
    kwargs = dict(task="omol", charge=0, spin=1, graph=graph, backend=backend, forceGroup=5,
                  math_mode=math_mode, chunk_size=chunk_size)
    if mixed:
        atoms = env.ml[:-1] if link else env.ml
        info = env.potential.createMixedSystem(
            top, system, atoms, returnInfo=True, mlLongRange=False,
            linkAtomDistances=[(6, 8, 0.087 * env.unit.nanometer)] if link else [], **kwargs)
        system, top = info["system"], info["topology"]
    else:
        system = env.potential.createSystem(top, **kwargs)
    force, = (env.force.cast(f) for f in system.getForces() if env.force.isinstance(f))
    x = env.np.asarray(pos.value_in_unit(env.unit.nanometer))
    if link:
        x = env.np.vstack([x, env.np.zeros(3)])
    return SimpleNamespace(top=top, system=system, force=force, x=x)


def _context(env, case, precision="mixed", reference=False, *, evaluation_only=False):
    platform = env.mm.Platform.getPlatformByName("Reference" if reference else "CUDA")
    props = {} if reference else {"Precision": precision, "DeterministicForces": "true"}
    # Verlet's kinetic energy requests forces even for getState(getEnergy=True).
    # Select a force-independent kinetic expression for flag-specific tests.
    integrator = env.mm.CustomIntegrator if evaluation_only else env.mm.VerletIntegrator
    ctx = env.mm.Context(case.system, integrator(0.0001), platform, props)
    _place(ctx, case.x)
    return ctx


def _place(context, xyz, box=None):
    if box is not None:
        context.setPeriodicBoxVectors(*box)
    context.setPositions(xyz)
    context.computeVirtualSites()


def _values(env, ctx, groups=-1, *, forces=True, energy=True):
    """Output in eV and eV/angstrom for the frozen acceptance file."""
    state = ctx.getState(getEnergy=energy, getForces=forces, groups=groups)
    kj = env.unit.kilojoules_per_mole
    ev = 96.48533288249877
    value = state.getPotentialEnergy().value_in_unit(kj) / ev if energy else None
    f = state.getForces(asNumpy=True).value_in_unit(kj / env.unit.nanometer) / (ev * 10) if forces else None
    return value, f


def _check(env, expected, actual, atoms=6, indices=None):
    np, limits = env.np, env.limits
    if actual[0] is not None:
        de = abs(expected[0] - actual[0])
        assert de <= limits["energy_abs_ev"] and de / atoms <= limits["energy_per_atom_ev"], de
    if actual[1] is not None:
        df = expected[1] - actual[1]
        if indices is not None:
            df = df[indices]
        rmse, max_error = np.sqrt(np.mean(df**2)), np.max(np.abs(df))
        assert rmse <= limits["force_rmse_ev_A"], rmse
        assert max_error <= limits["force_max_ev_A"], max_error


def _diagnostics(force, ctx):
    return {"model_sha256": force.getModelSha256(), "backend": force.getBackend(),
            "math_mode": force.getMathMode(), "chunk_size": force.getChunkSize(),
            "edges": force.getEdgeCount(ctx), "captures": force.getGraphCaptures(ctx),
            "edge_checkpointing": force.getEdgeCheckpointing(ctx),
            "gemm_plan": force.getGemmPlanSummary(ctx),
            "fallbacks": force.getFallbackCount(ctx), "host_syncs": force.getHostSyncCount(ctx),
            "separate_bias": force.getSeparateBiasCount(ctx),
            "geometry_cache_mib": force.getGeometryCacheMiB(),
            "geometry_cache_bytes": force.getGeometryCacheBytes(ctx),
            "geometry_cached_chunks": force.getGeometryCachedChunks(ctx),
            "geometry_builds": force.getGeometryBuildCount(ctx),
            "geometry_reuses": force.getGeometryReuseCount(ctx),
            "recaptures": force.getGraphRecaptures(ctx),
            "replays": force.getGraphReplays(ctx), "remapped": force.getReorderedParticleCount(ctx)}


def test_official_ef(record_property):
    env = _approved()
    from tools.uma import SOURCE, check_reference_roles

    np = env.np
    manifest = json.loads(Path(str(env.potential.checkpoint) + ".json").read_text())
    with np.load(os.environ["NETERO_GPU_REFERENCE"], allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        assert meta["device"] == "cpu" and meta["mode"] == "single_point"
        assert meta["energy_unit"] == "eV" and meta["force_unit"] == "eV/A"
        assert meta["source"] == manifest["source"] == SOURCE
        assert meta["checkpoint_sha256"] == manifest["provenance"]["checkpoint_sha256"]
        assert meta["tables"] == manifest["provenance"]["reference_tables"]
        check_reference_roles(manifest["provenance"], meta.get("reference_roles"))
        assert env.potential.sha256 == manifest["sha256"]
        frame = meta["frame"]
        assert manifest["format"] == "NETUMA02" and "system" not in manifest
        assert frame["task"] == "omol" and frame["task"] in manifest["tasks"]
        assert frame["charge"] == 0 and frame["spin"] == 1
        assert frame["z"] == [8, 1, 1, 8, 1, 1]
        assert frame.get("cell") is None
        case = _build(env)
        np.testing.assert_allclose(case.x * 10, frame["positions"], rtol=0, atol=1e-12)
        expected = float(data["energy"]), data["forces"]
        assert expected[1].shape == case.x.shape
    ctx = _context(env, case)
    actual = _values(env, ctx)
    _check(env, expected, actual)
    force_error = actual[1] - expected[1]
    direction = np.random.default_rng(13).normal(size=case.x.shape)
    direction /= np.linalg.norm(direction)
    derivatives = []
    for delta in (0.01, 0.004, 0.002):
        _place(ctx, case.x + direction * (delta / 10))
        plus = _values(env, ctx, forces=False)[0]
        _place(ctx, case.x - direction * (delta / 10))
        minus = _values(env, ctx, forces=False)[0]
        error = abs(float((minus - plus) / (2*delta) - np.sum(direction * actual[1])))
        derivatives.append(error)
        assert error <= env.limits["directional_ev_A"], error
    record_property("fairchem", json.dumps({
        "source": SOURCE, "checkpoint": meta["checkpoint_sha256"],
        "weight_kind": manifest["provenance"]["kind"], "model": manifest["model"]["model"],
        "energy_abs_ev": abs(expected[0] - actual[0]),
        "force_rmse_ev_A": float(np.sqrt(np.mean(force_error**2))),
        "force_max_ev_A": float(np.max(np.abs(force_error))),
        "directional_ev_A": derivatives}))


def test_backend_graph(precision, backend, record_property, monkeypatch):
    env = _approved()
    records = []
    for graph, recompute in ((False, "0"), (True, "0"), (True, "1")):
        monkeypatch.setenv("NETERO_RECOMPUTE", recompute)
        case = _build(env, graph=graph, backend=backend)
        cpu = _context(env, case, reference=True)
        ctx = _context(env, case, precision, evaluation_only=True)
        expected = _values(env, cpu)
        for _ in range(5):
            actual = _values(env, ctx)
            _check(env, expected, actual)
        _check(env, actual, _values(env, ctx, {5}, forces=False))
        _check(env, actual, _values(env, ctx, {5}, energy=False))
        _check(env, (0.0, env.np.zeros_like(case.x)), _values(env, ctx, {0}))
        if graph:
            _check(env, eager, actual)
        else:
            eager = actual
        counts = _diagnostics(case.force, ctx)
        assert counts["edges"] == case.force.getEdgeCount(cpu) > 0
        assert (counts["captures"] > 0) == graph
        assert (counts["replays"] > 0) == graph
        assert counts["math_mode"] == "fp32" and counts["chunk_size"] == 4096
        if backend == "cutlass":
            # The one-column energy projection must select the FP32 tile fallback.
            assert counts["fallbacks"] > 0
        records.append(dict(counts, graph=graph, recompute=recompute))
        del cpu, ctx
    record_property("graphs", json.dumps(records))


def test_separate_bias(math_mode, monkeypatch, record_property):
    env = _approved()
    monkeypatch.setenv("NETERO_SEPARATE_BIAS", "1")
    base = _build(env)
    cpu = _context(env, base, reference=True)
    reference = _values(env, cpu)
    records = []
    for graph in (False, True):
        case = _build(env, math_mode=math_mode, backend="cublaslt", graph=graph)
        ctx = _context(env, case)
        first = _values(env, ctx)
        before = _diagnostics(case.force, ctx)
        second = _values(env, ctx)
        after = _diagnostics(case.force, ctx)
        assert after["backend"] == "cublaslt" and after["math_mode"] == math_mode
        assert after["separate_bias"] == before["separate_bias"] > 0
        assert after["fallbacks"] == before["fallbacks"]
        assert (after["replays"] > 0) == graph
        for actual in (first, second):
            if math_mode == "fp32":
                _check(env, reference, actual)
            else:
                assert after["fallbacks"] == 0
                assert env.np.isfinite(actual[0]) and env.np.isfinite(actual[1]).all()
        records.append(dict(after, graph=graph, eligible=math_mode == "fp32",
                            energy_abs_ev=abs(second[0] - reference[0]),
                            force_max_ev_A=float(env.np.max(env.np.abs(second[1] - reference[1])))))
        del ctx
    record_property("separate_bias", json.dumps(records))


def _recover(env, case, graph):
    import pytest

    cpu = _context(env, case, reference=True)
    expected = _values(env, cpu)
    ctx = _context(env, case, evaluation_only=True)
    other = _context(env, case)
    count = len(case.x)
    _check(env, expected, _values(env, ctx), atoms=count)
    broken = case.x.copy()
    # Finite for OpenMM. Squaring this coordinate overflows FP32 in UMA.
    broken[0, 0] = 1e20
    for forces, energy in ((True, True), (False, True), (True, False)):
        _place(ctx, broken)
        if graph and not energy:
            # Force-only execution may defer a fault until the next explicit
            # status read. In the meantime no UMA force can reach OpenMM.
            invalid = _values(env, ctx, {5}, energy=False)
            env.np.testing.assert_array_equal(invalid[1], 0)
            _check(env, expected, _values(env, other), atoms=count)
            with pytest.raises(Exception, match="invalid UMA coordinates"):
                case.force.getEdgeCount(ctx)
        else:
            with pytest.raises(Exception, match="invalid UMA coordinates"):
                _values(env, ctx, forces=forces, energy=energy)
            _check(env, expected, _values(env, other), atoms=count)
        _place(ctx, case.x)
        _check(env, expected, _values(env, ctx), atoms=count)
        assert case.force.getEdgeCount(ctx) == case.force.getEdgeCount(cpu)
    if graph:
        # A host-side counter is also a diagnostic boundary. This input
        # fits FP32 squared distances but exceeds the grid integer range.
        broken[0, 0] = 1e12
        _place(ctx, broken)
        env.np.testing.assert_array_equal(_values(env, ctx, {5}, energy=False)[1], 0)
        with pytest.raises(Exception, match="invalid UMA coordinates"):
            case.force.getGraphReplays(ctx)
        _place(ctx, case.x)
        _check(env, expected, _values(env, ctx), atoms=count)
        # A valid frame must not silently clear an unreported force-only
        # failure. This time consume the notification with an energy request.
        _place(ctx, broken)
        env.np.testing.assert_array_equal(_values(env, ctx, {5}, energy=False)[1], 0)
        _place(ctx, case.x)
        with pytest.raises(Exception, match="invalid UMA coordinates"):
            _values(env, ctx, forces=False)
        _check(env, expected, _values(env, ctx), atoms=count)


def test_invalid_coordinates_recover(graph):
    env = _approved()
    _recover(env, _build(env, graph=graph), graph)


def test_isolated_lookup_recovery(tmp_path, record_property):
    env = _approved()
    # The paired dimer checkpoint may lack the optional UMA-M isolated table.
    # Exercise the fast path independently with a known synthetic table.
    from openmm_uma import MLPotential
    from tools.uma.fixture import MEDIUM, fixture

    path = tmp_path / "isolated-m.numa"
    fixture(path, MEDIUM, tiny=True)
    env.potential = MLPotential("uma", checkpoint=path)
    for graph in (False, True):
        case = _atoms(env, [8], env.np.zeros((1, 3)), graph=graph)
        _recover(env, case, graph)
    record_property("isolated_synthetic_m_sha256", env.potential.sha256)


def test_atom_reordering(precision, record_property):
    env = _approved()
    case = _build(env)
    # A cutoff force activates OpenMM's spatial reordering. Do not add
    # intramolecular exceptions that would combine all ML atoms in one group.
    nb = env.mm.NonbondedForce()
    nb.setNonbondedMethod(nb.CutoffNonPeriodic)
    nb.setCutoffDistance(0.25)
    for _ in case.x:
        nb.addParticle(0.01, 0.1, 0)
    case.system.addForce(nb)
    case.x = case.x[[3, 4, 5, 0, 1, 2]]
    cpu = _context(env, case, reference=True)
    ctx = _context(env, case, precision)
    _check(env, _values(env, cpu, {5}), _values(env, ctx, {5}))
    ctx.getIntegrator().step(2)
    _place(cpu, ctx.getState(getPositions=True).getPositions())
    _check(env, _values(env, cpu, {5}), _values(env, ctx, {5}))
    diagnostics = _diagnostics(case.force, ctx)
    assert diagnostics["remapped"] > 0, "reordering was not exercised"
    record_property("reordering", json.dumps(diagnostics))


def test_capacity_and_neighbors(monkeypatch, search, record_property):
    env = _approved()
    monkeypatch.setenv("NETERO_EDGE_CAPACITY", "2")
    monkeypatch.setenv("NETERO_SEARCH", search)
    # Initial disconnected positions require no edges, then a dense
    # multi-image cell forces at least a logical capacity increase.
    box = env.np.array([[0.54, 0, 0], [0.08, 0.56, 0], [-0.06, 0.03, 0.58]])
    # OpenMM specializes its kernels for rectangular or triclinic boxes
    # when creating a Context. Start tilted before any trial deformations.
    initial = env.np.array([[8., 0, 0], [0.1, 8., 0], [-0.1, 0.03, 8.]])
    case = _build(env, box=initial)
    isolated = env.np.arange(6)[:, None] * env.np.array([[1.1, 0, 0]])
    cpu = _context(env, case, reference=True)
    ctx = _context(env, case)
    records = []
    # Two bins along each fractional coordinate. Crossing the face puts the
    # same source bin under two possible translations. Only one may contribute.
    ordinary = env.np.array([[1.65, 0, 0], [0.42, 1.68, 0], [-0.25, 0.31, 1.74]])
    wrapped = case.x.copy()
    wrapped[3:] += ordinary[0] - 2*ordinary[1] + ordinary[2]
    for positions, vectors in [(isolated, initial), (case.x, box),
                               (case.x + box[0], box), (case.x, ordinary), (wrapped, ordinary),
                               (isolated, initial)]:
        for current in (cpu, ctx):
            _place(current, positions, vectors)
        expected = _values(env, cpu)
        for _ in range(4):
            _check(env, expected, _values(env, ctx))
        record = _diagnostics(case.force, ctx)
        assert record["edges"] == case.force.getEdgeCount(cpu)
        records.append(record)
    assert records[0]["edges"] == records[-1]["edges"] == 0
    assert records[1]["edges"] == records[2]["edges"] > 30
    assert records[3]["edges"] == records[4]["edges"] == 30
    # Growth within reserved device storage need not recapture the graph.
    assert records[0]["captures"] > 0 and records[-1]["replays"] > records[0]["replays"]
    record_property("growth", json.dumps(records))


def test_partial_and_rollback(selection):
    env = _approved()
    link = selection == "link"
    initial = env.np.array([[4., 0, 0], [0.1, 4., 0], [-0.1, 0.03, 4.]])
    case = _build(env, mixed=True, link=link, box=initial)
    cpu = _context(env, case, reference=True)
    ctx = _context(env, case)
    baseline = _values(env, ctx)
    snapshot = ctx.createCheckpoint()
    box = env.np.array([[3.7, 0, 0], [0.3, 3.9, 0], [-0.3, 0.1, 4.0]])
    new = case.x.copy()
    new[6:9] += box[0] + env.np.array([0.03, 0.02, 0.01])
    for current in (ctx, cpu):
        _place(current, new, box)
    ml = _values(env, ctx, {5})
    # Only compare real particles after distributing the virtual-site force.
    _check(env, _values(env, cpu, {5}), ml, indices=list(range(9)) if link else env.ml)
    mm = _values(env, ctx, {0})
    _check(env, (ml[0] + mm[0], ml[1] + mm[1]), _values(env, ctx), atoms=9)
    ctx.loadCheckpoint(snapshot)
    _check(env, baseline, _values(env, ctx), atoms=9)
    _place(cpu, case.x, initial)
    _check(env, _values(env, cpu, {5}), _values(env, ctx, {5}), indices=list(range(9)))


def test_context_isolation_and_xml():
    env = _approved()
    case = _build(env)
    first = _context(env, case)
    baseline = _values(env, first)
    second = _context(env, case)
    moved = case.x.copy()
    moved[0, 1] += 0.034
    _place(second, moved)
    cpu = _context(env, case, reference=True)
    _place(cpu, moved)
    for _ in range(4):
        _check(env, _values(env, cpu), _values(env, second))
    assert case.force.getGraphReplays(second) > case.force.getGraphReplays(first)
    del second
    _check(env, baseline, _values(env, first))
    xml = env.mm.XmlSerializer.serialize(case.system)
    case.system = env.mm.XmlSerializer.deserialize(xml)
    rebuilt = _context(env, case)
    _check(env, baseline, _values(env, rebuilt))


def test_dynamics(ensemble, record_property):
    env = _approved()
    case = _build(env, mixed=ensemble == "NPT")
    mm, np, unit = env.mm, env.np, env.unit
    dt = 0.0001  # ps
    if ensemble == "NVE":
        integrator = mm.VerletIntegrator(dt)
    else:
        integrator = mm.LangevinMiddleIntegrator(300, 1.0, dt)
        integrator.setRandomNumberSeed(206)
    integrator.setConstraintTolerance(env.limits["constraint_relative"])
    if ensemble == "NPT":
        barostat = mm.MonteCarloBarostat(1.0, 300.0, 5)
        barostat.setRandomNumberSeed(199)
        case.system.addForce(barostat)
    simulation = env.app.Simulation(case.top, case.system, integrator,
                                    mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    ctx = simulation.context
    ctx.setPositions(case.x)
    ctx.applyConstraints(env.limits["constraint_relative"])
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, 71)
    simulation.step(2)
    cpu = _context(env, case, reference=True)
    energies, volumes, kinetic, errors = [], [], [], []
    stride = 50 if ensemble == "NVE" else 10
    for step in range(11):
        if step:
            simulation.step(stride)
        state = ctx.getState(getEnergy=True, getPositions=True)
        ke = state.getKineticEnergy().value_in_unit(unit.kilojoules_per_mole)
        kinetic.append(ke)
        energies.append((ke + state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)) /
                        (96.48533288249877 * case.system.getNumParticles()))
        volumes.append(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3))
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        _place(cpu, positions, state.getPeriodicBoxVectors())
        _check(env, _values(env, cpu, {5}), _values(env, ctx, {5}))
        for i in range(case.system.getNumConstraints()):
            a, b, length = case.system.getConstraintParameters(i)
            ratio = np.linalg.norm(positions[a]-positions[b]) / length.value_in_unit(unit.nanometer)
            errors.append(abs(ratio - 1))
    assert np.isfinite(energies + volumes + kinetic).all()
    assert min(kinetic) > 0 and min(volumes) > 0
    drift = float(np.polyfit(np.arange(len(energies))*stride*dt, energies, 1)[0])
    if ensemble == "NVE":
        assert abs(drift) <= env.limits["nve_ev_atom_ps"], drift
    if ensemble == "NPT":
        assert np.ptp(volumes) > 0 and max(errors) <= env.limits["constraint_relative"]
    state_before = _values(env, ctx)
    checkpoint = ctx.createCheckpoint()
    simulation.step(5)
    ctx.loadCheckpoint(checkpoint)
    _check(env, state_before, _values(env, ctx))
    simulation.step(5)
    assert simulation.currentStep == 2 + 10*stride + 5
    record_property("trajectory", json.dumps({
        "ps_between_samples": stride * dt, "ev_atom": energies, "kinetic_kj_mol": kinetic,
        "volume_nm3": volumes, "slope_ev_atom_ps": drift, "max_constraint_error": max(errors, default=0),
        **_diagnostics(case.force, ctx)}))


def _atoms(env, z, xyz, *, box=None, graph=True, chunk_size=4096, task="omol", charge=0, spin=1,
           geometry_cache_mib=256):
    top = env.app.Topology()
    residue = top.addResidue("ML", top.addChain())
    for i, number in enumerate(z):
        top.addAtom(f"A{i}", env.app.Element.getByAtomicNumber(number), residue)
    if box is not None:
        top.setPeriodicBoxVectors(tuple(env.mm.Vec3(*v) for v in box))
    system = env.potential.createSystem(top, task=task, charge=charge, spin=spin, graph=graph,
                                        chunk_size=chunk_size, forceGroup=5, geometry_cache_mib=geometry_cache_mib)
    force, = (env.force.cast(f) for f in system.getForces() if env.force.isinstance(f))
    return SimpleNamespace(top=top, system=system, force=force, x=xyz)


def _chunk_frames(np, size):
    # Each separated 4x4x4 subgrid is a complete directed graph. Choose the
    # component sizes to sum to size-2, then toggle two additional dimers.
    remaining = size - 2
    points = []
    origin = 0.0
    while remaining:
        n = (1 + isqrt(1 + 4*remaining)) // 2
        points.extend((origin + .1*(i % 4), .1*((i//4) % 4), .1*(i//16)) for i in range(n))
        remaining -= n*(n-1)
        origin += 1.7
    points.extend([(origin, 0, 0), (origin, .61, 0), (origin+1.7, 0, 0), (origin+1.7, .61, 0)])
    x = np.array(points, dtype=float)
    x[:-4] += np.random.default_rng(70).uniform(-.002, .002, size=x[:-4].shape)
    # Move less than half the skin to exercise changes in active count without
    # rebuilding the candidates, including a partially occupied second chunk.
    for count in (0, 1, 2, 0):
        frame = x.copy()
        frame[-3::2, 1][:count] = .59
        yield size - 2 + 2*count, frame


def _check_geometry(row, layers, chunks, stored, *, forces=True):
    passes = (layers + 1) * (2 if forces else 1)
    assert row["geometry_cached_chunks"] == stored, row
    assert row["geometry_builds"] == stored + (chunks - stored)*passes, row
    assert row["geometry_reuses"] == stored*(passes - 1), row
    assert 0 <= row["geometry_cache_bytes"] <= row["geometry_cache_mib"] * 2**20


def test_chunk_boundary(chunk_size, record_property, monkeypatch):
    env = _approved()
    monkeypatch.setenv("NETERO_RECOMPUTE", "0")
    model = json.loads(Path(str(env.potential.checkpoint) + ".json").read_text())["model"]
    frames = list(_chunk_frames(env.np, chunk_size))
    x = frames[0][1]
    assert len(x)**2 > chunk_size
    frames.append((0, env.np.arange(len(x))[:, None] * env.np.array([[.7, 0, 0]])))
    frames.append(frames[0])
    expected, eager, records = {}, {}, []
    for graph in (False, True):
        case = _atoms(env, [6]*len(x), x, graph=graph, chunk_size=chunk_size, geometry_cache_mib=0)
        assert case.force.getChunkSize() == chunk_size
        ctx = _context(env, case)
        if not graph:
            cpu = _context(env, case, reference=True)
        for edges, xyz in frames:
            if edges not in expected:
                _place(cpu, xyz)
                expected[edges] = _values(env, cpu)
                assert case.force.getEdgeCount(cpu) == edges
            _place(ctx, xyz)
            actual = _values(env, ctx)
            _check(env, expected[edges], actual, atoms=len(x))
            if graph:
                _check(env, eager[edges], actual, atoms=len(x))
            else:
                eager[edges] = actual
            row = _diagnostics(case.force, ctx)
            assert row["edges"] == edges and (row["captures"] > 0) == graph
            chunks = (edges + chunk_size - 1)//chunk_size
            assert row["geometry_cache_mib"] == 0
            _check_geometry(row, model["layers"], chunks, int(chunks == 1))
            records.append(row)
        if graph:
            assert records[-1]["replays"] > records[-len(frames)]["replays"]
            assert records[-1]["recaptures"] == records[-len(frames)]["recaptures"]
        else:
            del cpu
        del ctx
    record_property("chunks", json.dumps(records))


def test_multichunk_geometry(monkeypatch, record_property):
    env = _approved()
    model = json.loads(Path(str(env.potential.checkpoint) + ".json").read_text())["model"]
    n, width = 52, 512
    x = env.np.array([(.1*(i % 4), .1*((i//4) % 4), .1*(i//16)) for i in range(n)])
    x += env.np.random.default_rng(123).uniform(-.002, .002, size=x.shape)
    count = n*(n-1)
    chunks = (count + width - 1)//width
    # One stored chunk holds Wigner jets, the source permutation and two CSR tables.
    jets = {2: 35, 4: 115}[model["degree"]]
    slot = ((width*(jets*16 + 4) + 8*(n+1) + 63)//64)*64
    cpu_case = _atoms(env, [6]*n, x, chunk_size=width)
    cpu = _context(env, cpu_case, reference=True)
    expected = _values(env, cpu)
    assert cpu_case.force.getEdgeCount(cpu) == count
    records = []
    for graph in (False, True):
        for budget, recompute in ((0, "0"), (1, "0"), (256, "0"), (256, "1")):
            monkeypatch.setenv("NETERO_RECOMPUTE", recompute)
            case = _atoms(env, [6]*n, x, graph=graph, chunk_size=width, geometry_cache_mib=budget)
            ctx = _context(env, case, evaluation_only=True)
            for forces in (True, False, True):
                actual = _values(env, ctx, forces=forces)
                _check(env, expected, actual, atoms=n)
                row = _diagnostics(case.force, ctx)
                assert row["edges"] == count and row["geometry_cache_mib"] == budget
                assert row["geometry_cache_bytes"] % slot == 0
                if recompute == "1" or budget == 0:
                    stored = 0
                    assert row["geometry_cache_bytes"] == 0
                elif budget == 1:
                    stored = 2**20//slot
                    assert 0 < stored < chunks - 1
                    assert row["geometry_cache_bytes"] == stored*slot
                else:
                    stored = chunks
                    assert row["geometry_cache_bytes"] >= (chunks-1)*slot
                _check_geometry(row, model["layers"], chunks, stored, forces=forces)
                records.append(dict(row, graph=graph, forces=forces, recompute=recompute))
            assert (row["replays"] > 0) == graph
            del ctx
    record_property("geometry", json.dumps(records))


def test_isolated_after_periodic(record_property):
    env = _approved()
    cube = env.np.eye(3)
    # The 1.01 A box has 1188 skin candidates, 894 inside 6 A. The shell
    # containing rank 300 ends at edge 304 after the non-strict tie rule.
    case = _atoms(env, [8], env.np.zeros((1, 3)), box=.101*cube)
    cpu = _context(env, case, reference=True)
    ctx = _context(env, case)
    records = []
    for length, count in ((.101, 304), (2., 0), (.50, 6), (2., 0)):
        for current in (cpu, ctx):
            _place(current, case.x, length*cube)
        expected, actual = _values(env, cpu), _values(env, ctx)
        _check(env, expected, actual, atoms=1)
        row = _diagnostics(case.force, ctx)
        assert row["edges"] == case.force.getEdgeCount(cpu) == count
        if count == 0:
            env.np.testing.assert_array_equal(actual[1], 0)
        records.append(row)
    record_property("isolated", json.dumps(records))


def test_force_only_no_host_sync(record_property):
    env = _approved()
    case = _build(env)
    cpu = _context(env, case, reference=True)
    ctx = _context(env, case)
    ctx.setVelocitiesToTemperature(300*env.unit.kelvin, 156)
    integrator = ctx.getIntegrator()
    integrator.step(3)
    before = _diagnostics(case.force, ctx)
    # No state reads, energy requests or diagnostic calls inside the window.
    integrator.step(16)
    after = _diagnostics(case.force, ctx)
    for key in ("host_syncs", "fallbacks", "separate_bias", "recaptures", "captures"):
        assert before[key] == after[key], (key, before, after)
    assert after["replays"] - before["replays"] >= 16
    xyz = ctx.getState(getPositions=True).getPositions(asNumpy=True)
    assert not env.np.array_equal(case.x, xyz.value_in_unit(env.unit.nanometer))
    _place(cpu, xyz)
    _check(env, _values(env, cpu), _values(env, ctx))
    record_property("force_only", json.dumps({"before": before, "after": after}))


def test_generic_model_contexts():
    env = _approved()
    water = _build(env)
    cpu = _context(env, water, reference=True)
    ctx = _context(env, water)
    baseline = _values(env, cpu)
    for task, charge, spin in (("omol", 1, 2), ("omat", 0, 0)):
        case = _atoms(env, [6, 1, 1], water.x[:3], task=task, charge=charge, spin=spin)
        assert case.force.getModelSha256() == water.force.getModelSha256()
        other_cpu = _context(env, case, reference=True)
        other_ctx = _context(env, case)
        for _ in range(2):
            _check(env, _values(env, other_cpu), _values(env, other_ctx), atoms=3)
            _check(env, baseline, _values(env, ctx))
        del other_cpu, other_ctx


def test_tf32_advisory(record_property):
    env = _approved()
    base = _build(env)
    cpu = _context(env, base, reference=True)
    strict = _context(env, base)
    reference = _values(env, strict)
    _check(env, _values(env, cpu), reference)
    case = _build(env, math_mode="tf32", backend="cublaslt")
    ctx = _context(env, case)
    actual = _values(env, ctx)
    row = _diagnostics(case.force, ctx)
    assert row["math_mode"] == "tf32" and row["backend"] == "cublaslt"
    delta = actual[1] - reference[1]
    assert env.np.isfinite(actual[0]) and env.np.isfinite(delta).all()
    row.update(eligible=False, energy_abs_ev=abs(actual[0] - reference[0]),
               force_rmse_ev_A=float(env.np.sqrt(env.np.mean(delta**2))),
               force_max_ev_A=float(env.np.max(env.np.abs(delta))))
    record_property("tf32_advisory", json.dumps(row))


def test_while_multichunk_17(record_property):
    env = _approved()
    np = env.np
    rng = np.random.default_rng(92)
    # 24-atom cluster (552 edges > chunk_size=512 -> 2 active chunks) plus
    # well-separated atoms so N=91 -> maxChunks=16 (static) and N=92 -> maxChunks=17 (WHILE).
    cluster = np.array([(.1 * (i % 4), .1 * ((i // 4) % 4), .1 * (i // 16)) for i in range(24)])
    cluster += rng.uniform(-.002, .002, size=cluster.shape)
    records = []
    for n in (91, 92):
        extra = np.array([[2.0 + 1.0 * i, 0.0, 0.0] for i in range(n - 24)])
        xyz = np.vstack([cluster, extra])
        case = _atoms(env, [6] * n, xyz, graph=True, chunk_size=512, geometry_cache_mib=16)
        cpu = _context(env, case, reference=True)
        expected = _values(env, cpu)
        ctx = _context(env, case)
        first = _values(env, ctx)
        second = _values(env, ctx)
        _check(env, expected, first, atoms=n)
        _check(env, expected, second, atoms=n)
        row = _diagnostics(case.force, ctx)
        assert row["edges"] == 552
        assert row["captures"] > 0 and row["replays"] > 0 and row["recaptures"] == 0
        assert row["edge_checkpointing"] == "recompute_per_chunk"
        records.append(dict(row, n=n))
        del cpu, ctx
    record_property("while_multichunk_17", json.dumps(records))


def test_ozaki_advisory(monkeypatch, record_property):
    env = _approved()
    np = env.np
    # 24-atom dense cluster gives 552 edges (rows=560 -> ozakiEligible on both UMA-S and UMA-M).
    xyz = np.array([(.1 * (i % 4), .1 * ((i // 4) % 4), .1 * (i // 16)) for i in range(24)])
    xyz += np.random.default_rng(77).uniform(-.002, .002, size=xyz.shape)
    top = env.app.Topology()
    res = top.addResidue("ML", top.addChain())
    for i in range(24):
        top.addAtom(f"C{i}", env.app.Element.getByAtomicNumber(6), res)
    strict_sys = env.potential.createSystem(top, task="omol", charge=0, spin=1, graph=True,
                                            backend="cublaslt", math_mode="fp32", forceGroup=5)
    strict_force, = (env.force.cast(f) for f in strict_sys.getForces() if env.force.isinstance(f))
    strict_case = SimpleNamespace(top=top, system=strict_sys, force=strict_force, x=xyz)
    cpu = _context(env, strict_case, reference=True)
    ref_cpu = _values(env, cpu)
    strict_ctx = _context(env, strict_case)
    ref_gpu = _values(env, strict_ctx)
    _check(env, ref_cpu, ref_gpu, atoms=24)
    strict_diag = _diagnostics(strict_force, strict_ctx)
    assert "ozaki_plans=0" in strict_diag["gemm_plan"]
    del cpu, strict_ctx

    monkeypatch.setenv("NETERO_OZAKI_FORCE", "1")
    oz_sys = env.potential.createSystem(top, task="omol", charge=0, spin=1, graph=True,
                                        backend="cublaslt", math_mode="ozaki", forceGroup=5)
    oz_force, = (env.force.cast(f) for f in oz_sys.getForces() if env.force.isinstance(f))
    oz_case = SimpleNamespace(top=top, system=oz_sys, force=oz_force, x=xyz)
    oz_ctx = _context(env, oz_case)
    actual = _values(env, oz_ctx)
    row = _diagnostics(oz_force, oz_ctx)
    assert row["math_mode"] == "ozaki" and "ozaki_plans=0" not in row["gemm_plan"]
    delta = actual[1] - ref_gpu[1]
    assert np.isfinite(actual[0]) and np.isfinite(delta).all()
    _check(env, ref_cpu, actual, atoms=24)
    row.update(eligible=False, energy_abs_ev=abs(actual[0] - ref_gpu[0]),
               force_rmse_ev_A=float(np.sqrt(np.mean(delta**2))),
               force_max_ev_A=float(np.max(np.abs(delta))))
    record_property("ozaki_advisory", json.dumps(row))


def test_bucket_boundary_oscillation():
    env = _approved()
    np = env.np
    # 27-atom cluster (capacity=702, rows=704 -> buckets 512,576,640,704).
    grid = np.array([(i % 3, (i // 3) % 3, i // 9) for i in range(27)], dtype=float)
    jitter = np.random.default_rng(123).uniform(-0.001, 0.001, size=grid.shape)
    frames = [
        grid * 0.27 + jitter,  # ~370 edges -> bucket 512
        grid * 0.25 + jitter,  # ~514 edges -> bucket 576
        grid * 0.23 + jitter,  # ~610 edges -> bucket 640
        grid * 0.195 + jitter, # ~694 edges -> bucket 704
        grid * 0.27 + jitter,  # back to bucket 512
        grid * 1.00 + jitter,  # 0 edges -> bucket 512
        grid * 0.23 + jitter,  # back to bucket 640
    ]
    top = env.app.Topology()
    res = top.addResidue("ML", top.addChain())
    for i in range(27):
        top.addAtom(f"C{i}", env.app.Element.getByAtomicNumber(6), res)
    sys_obj = env.potential.createSystem(top, task="omol", charge=0, spin=1, graph=True,
                                         backend="cublaslt", math_mode="fp32", forceGroup=5)
    force, = (env.force.cast(f) for f in sys_obj.getForces() if env.force.isinstance(f))
    case = SimpleNamespace(top=top, system=sys_obj, force=force, x=frames[0])
    cpu = _context(env, case, reference=True)
    ctx = _context(env, case)
    diag = _diagnostics(force, ctx)
    assert "pred_plans=" in diag["gemm_plan"] and "pred_plans=0" not in diag["gemm_plan"]

    # First verify E/F parity across every bucket boundary (including 0 edges).
    seen_edges = []
    for x in frames:
        cpu.setPositions(x)
        ctx.setPositions(x)
        ref = _values(env, cpu)
        act = _values(env, ctx)
        _check(env, ref, act, atoms=27)
        seen_edges.append(force.getEdgeCount(ctx))
    assert any(0 < e <= 512 for e in seen_edges)
    assert any(512 < e <= 576 for e in seen_edges)
    assert any(576 < e <= 640 for e in seen_edges)
    assert any(e > 640 for e in seen_edges)
    assert any(e == 0 for e in seen_edges)

    # Now verify steady force-only oscillation causes zero host syncs and zero recaptures.
    ctx.setPositions(frames[0])
    ctx.getState(getForces=True)  # capture force-only graph
    syncs0 = force.getHostSyncCount(ctx)
    recap0 = force.getGraphRecaptures(ctx)
    replays0 = force.getGraphReplays(ctx)
    for x in frames:
        ctx.setPositions(x)
        ctx.getState(getForces=True)
    assert force.getHostSyncCount(ctx) == syncs0
    assert force.getGraphRecaptures(ctx) == recap0
    assert force.getGraphReplays(ctx) == replays0 + len(frames)
