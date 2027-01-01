"""Approved-only tests. Collection must not import or interrogate a platform."""

import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace


def pytest_generate_tests(metafunc):
    cases = {
        "test_backend_graph": ("precision,backend", list(itertools.product(
            ("single", "mixed"), ("custom", "cublaslt", "cutlass")))),
        "test_atom_reordering": ("precision", ["single", "mixed"]),
        "test_capacity_and_neighbors": ("search", ["pairs", "cells"]),
        "test_partial_and_rollback": ("selection", ["noncontiguous", "link"]),
        "test_dynamics": ("ensemble", ["NVE", "NVT", "NPT"]),
    }
    if metafunc.function.__name__ in cases:
        metafunc.parametrize(*cases[metafunc.function.__name__])


def _approved():
    from openmm_uma.approval import require_gpu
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


def _build(env, *, mixed=False, graph=True, backend="custom", link=False, box=None):
    top, system, pos = env.water(mixed)
    if box is not None:
        top.setPeriodicBoxVectors(tuple(env.mm.Vec3(*v) for v in box))
        if mixed:
            system.setDefaultPeriodicBoxVectors(*top.getPeriodicBoxVectors())
    kwargs = dict(task="omol", charge=0, spin=1, graph=graph, backend=backend, forceGroup=5)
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


def _context(env, case, precision="mixed", reference=False):
    platform = env.mm.Platform.getPlatformByName("Reference" if reference else "CUDA")
    props = {} if reference else {"Precision": precision, "DeterministicForces": "true"}
    ctx = env.mm.Context(case.system, env.mm.VerletIntegrator(0.0001), platform, props)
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
            "edges": force.getEdgeCount(ctx), "captures": force.getGraphCaptures(ctx),
            "recaptures": force.getGraphRecaptures(ctx),
            "replays": force.getGraphReplays(ctx), "remapped": force.getReorderedParticleCount(ctx)}


def test_official_ef(record_property):
    env = _approved()
    from tools.uma.lower import SOURCE

    np = env.np
    manifest = json.loads(Path(str(env.potential.checkpoint) + ".json").read_text())
    with np.load(os.environ["NETERO_GPU_REFERENCE"], allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        assert meta["device"] == "cpu" and meta["mode"] == "single_point"
        assert meta["energy_unit"] == "eV" and meta["force_unit"] == "eV/A"
        assert meta["source"] == manifest["source"] == SOURCE
        assert meta["checkpoint_sha256"] == manifest["provenance"]["checkpoint_sha256"]
        assert meta["tables"] == manifest["provenance"]["reference_tables"]
        assert env.potential.sha256 == manifest["sha256"]
        frame = meta["frame"]
        assert all(frame[k] == manifest["system"][k] for k in ("task", "charge", "spin", "z"))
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
    for recompute in (False, True):
        for graph in (False, True):
            monkeypatch.setenv("NETERO_RECOMPUTE", str(int(recompute)))
            case = _build(env, graph=graph, backend=backend)
            cpu = _context(env, case, reference=True)
            ctx = _context(env, case, precision)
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
            records.append(dict(counts, recompute=recompute, graph=graph))
            del cpu, ctx
    record_property("graphs", json.dumps(records))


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
    # multi-image cell forces the old graph's buffers to grow.
    box = env.np.array([[0.54, 0, 0], [0.08, 0.56, 0], [-0.06, 0.03, 0.58]])
    # OpenMM specializes its kernels for rectangular or triclinic boxes
    # when creating a Context. Start tilted before any trial deformations.
    initial = env.np.array([[8., 0, 0], [0.1, 8., 0], [-0.1, 0.03, 8.]])
    case = _build(env, box=initial)
    isolated = env.np.arange(6)[:, None] * env.np.array([[1.1, 0, 0]])
    cpu = _context(env, case, reference=True)
    ctx = _context(env, case)
    records = []
    for positions, vectors in [(isolated, initial), (case.x, box),
                               (case.x + box[0], box), (isolated, initial)]:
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
    assert records[1]["captures"] > records[0]["captures"] > 0
    assert records[-1]["replays"] > 0
    assert records[1]["recaptures"] > 0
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
