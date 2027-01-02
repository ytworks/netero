"""Approved-only tests for the pinned CUDA wheel. Collection uses only stdlib."""

import io
import itertools
import json
import os
from types import SimpleNamespace
from pathlib import Path


def pytest_generate_tests(metafunc):
    # Keep the repository's stdlib unittest discovery free of pytest imports.
    cases = {
        "test_ccma_boundary": ("count,precision",
                              list(itertools.product((0, 1024, 1025), ("single", "mixed")))),
        "test_constraints": ("policy", ["AllBonds", "HAngles"]),
        "test_ccma_npt": ("barostat", ["stock", "plugin"]),
        "test_nonbonded": ("method", ["PME", "LJPME"]),
        "test_combined_graph": ("graph", [False, True]),
    }
    names, values = cases[metafunc.function.__name__]
    ids = None
    if names == "count,precision":
        ids = [f"{n or 'settle-shake'}-{p}" for n, p in values]
    if names == "graph":
        ids = ["eager", "graph"]
    metafunc.parametrize(names, values, ids=ids)


def _environment(monkeypatch, graph=True):
    from tools.approval import require_gpu
    require_gpu()
    monkeypatch.setenv("CUPO_PLUGIN_CUDA_GRAPH", str(int(graph)))
    monkeypatch.setenv("CUPO_PLUGIN_WHOLE_STEP_GRAPH", "1")
    import numpy as np
    import openmm as mm
    from openmm import app, unit
    from openmm_uma import cupotential as cupo

    _, nv, _ = cupo._load()
    return SimpleNamespace(np=np, mm=mm, app=app, unit=unit, nv=nv, cupo=cupo)


def _context(env, system, xyz, precision="mixed", backend="cupotential", friction=0.0):
    integrator = env.cupo.create_integrator(300, friction, 0.001, backend=backend, seed=835)
    context = env.mm.Context(system, integrator, env.mm.Platform.getPlatformByName("CUDA"),
                             {"Precision": precision, "DeterministicForces": "true"})
    context.setPositions(xyz)
    context.setVelocities(env.np.random.default_rng(184).normal(0, 0.08, (len(xyz), 3)))
    return context, integrator


def _snapshot(env, context):
    state = context.getState(positions=True, velocities=True, forces=True, energy=True)
    nm, ps, kj = env.unit.nanometer, env.unit.picosecond, env.unit.kilojoule_per_mole
    result = (state.getPositions(asNumpy=True).value_in_unit(nm),
              state.getVelocities(asNumpy=True).value_in_unit(nm / ps),
              state.getForces(asNumpy=True).value_in_unit(kj / nm),
              env.np.array([state.getPotentialEnergy().value_in_unit(kj),
                            state.getKineticEnergy().value_in_unit(kj)]),
              state.getTime().value_in_unit(ps), state.getStepCount())
    assert all(env.np.isfinite(item).all() for item in result)
    return result


def _constrained_system(env, count):
    # Independent water triangle and equal-arm hydrogen star. The rest are
    # short, non-star chains, so exactly count constraints need CCMA.
    system = env.mm.System()
    positions = []

    def block(masses, xyz, edges):
        start = len(positions)
        for mass, pos in zip(masses, xyz, strict=True):
            system.addParticle(mass)
            positions.append(pos)
        for i, j in edges:
            distance = env.np.linalg.norm(env.np.subtract(xyz[i], xyz[j]))
            system.addConstraint(start + i, start + j, distance)

    block([16, 1, 1], [(0, 0, 0), (.1, 0, 0), (0, .1, 0)], [(0, 1), (0, 2), (1, 2)])
    block([12, 1, 1], [(.4, 0, 0), (.5, 0, 0), (.4, 0, .1)], [(0, 1), (0, 2)])
    for i in range(count // 4):
        n = 4 + (count % 4 if i == 0 else 0)
        xyz = [(.12*j, .09*(j % 2) + .01*(i % 16), .01*(i // 16)) for j in range(n + 1)]
        block([12] * (n + 1), xyz, [(j, j + 1) for j in range(n)])
    assert system.getNumConstraints() == 5 + count
    spring = env.mm.CustomExternalForce("1.5*(x*x+y*y+z*z)")
    for i in range(len(positions)):
        spring.addParticle(i, [])
    system.addForce(spring)
    return system, positions


def _check_bonds(env, system, positions, precision, tolerance=1e-5):
    np = env.np
    for index in range(system.getNumConstraints()):
        i, j, length = system.getConstraintParameters(index)
        target = length.value_in_unit(env.unit.nanometer)
        allowed = target * tolerance
        if precision == "single":
            half_ulp = 0.5 * np.spacing(np.abs(positions[[i, j]]).astype(np.float32))
            allowed += np.linalg.norm(half_ulp.sum(axis=0))
        error = abs(np.linalg.norm(positions[i] - positions[j]) - target)
        assert error <= allowed, (i, j, error, allowed)


def _stock_step(env, system, xyz, precision):
    context, integrator = _context(env, system, xyz, precision, "openmm")
    integrator.step(1)
    return _snapshot(env, context)


def _check_first(env, expected, context, integrator):
    integrator.step(1)
    actual = _snapshot(env, context)
    for a, b, threshold in zip(actual[:2], expected[:2], (5e-7, 5e-4), strict=True):
        env.np.testing.assert_allclose(a, b, rtol=0, atol=threshold)


def test_ccma_boundary(monkeypatch, count, precision):
    env = _environment(monkeypatch)
    system, xyz = _constrained_system(env, count)
    reference = _stock_step(env, system, xyz, precision)
    context, integrator = _context(env, system, xyz, precision)
    _check_first(env, reference, context, integrator)
    integrator.step(80)
    saved = _snapshot(env, context)
    _check_bonds(env, system, saved[0], precision)
    integrator.setFriction(1.5)
    integrator.setConstraintTolerance(1e-6)
    checkpoint = context.createCheckpoint()
    integrator.step(80)
    expected = _snapshot(env, context)
    context.loadCheckpoint(checkpoint)
    for a, b in zip(saved, _snapshot(env, context), strict=True):
        env.np.testing.assert_array_equal(a, b)
    integrator.step(80)
    actual = _snapshot(env, context)
    for result in (expected, actual):
        _check_bonds(env, system, result[0], precision, 1e-6)
        assert result[5] == 161
    captures, replays = integrator.getWholeStepGraphCaptureCount(), integrator.getWholeStepGraphReplayCount()
    if count <= 1024:
        assert captures > 0 and replays > 0
        for a, b in zip(expected, actual, strict=True):
            env.np.testing.assert_array_equal(a, b)
    else:
        assert (captures, replays) == (0, 0)
        # OpenMM checks multi-block CCMA convergence on the host.
        single = precision == "single"
        x, v = (5e-6, 5e-4) if single else (1e-8, 5e-6)
        for i, atol in enumerate((x, v, 3*x + 1e-6)):
            env.np.testing.assert_allclose(actual[i], expected[i], atol=atol, rtol=0)
        env.np.testing.assert_allclose(actual[3], expected[3], rtol=2e-6 if single else 2e-8, atol=0)
        assert actual[4:] == expected[4:]


def test_constraints(monkeypatch, policy):
    env = _environment(monkeypatch)
    # H-O-C-C has a single additional H-O-C angle under HAngles.
    app = env.app
    xml = """<ForceField>
    <AtomTypes>
      <Type name="H" class="H" element="H" mass="1"/>
      <Type name="O" class="O" element="O" mass="16"/>
      <Type name="C" class="C" element="C" mass="12"/>
    </AtomTypes>
    <Residues><Residue name="TST">
      <Atom name="H" type="H"/><Atom name="O" type="O"/>
      <Atom name="C1" type="C"/><Atom name="C2" type="C"/>
      <Bond from="0" to="1"/><Bond from="1" to="2"/><Bond from="2" to="3"/>
    </Residue></Residues>
    <HarmonicBondForce>
      <Bond class1="H" class2="O" length=".1" k="300"/>
      <Bond class1="O" class2="C" length=".15" k="300"/>
      <Bond class1="C" class2="C" length=".15" k="300"/>
    </HarmonicBondForce>
    <HarmonicAngleForce>
      <Angle class1="H" class2="O" class3="C" angle="1.5707963267948966" k="40"/>
      <Angle class1="O" class2="C" class3="C" angle="1.5707963267948966" k="40"/>
    </HarmonicAngleForce></ForceField>"""
    topology = app.Topology()
    residue = topology.addResidue("TST", topology.addChain())
    atoms = [topology.addAtom(name, app.Element.getBySymbol(name[0]), residue)
             for name in ("H", "O", "C1", "C2")]
    for a, b in zip(atoms[:-1], atoms[1:], strict=True):
        topology.addBond(a, b)
    system = app.ForceField(io.StringIO(xml)).createSystem(
        topology, constraints=getattr(app, policy), removeCMMotion=False)
    assert system.getNumConstraints() == (4 if policy == "HAngles" else 3)
    xyz = [(0, 0, 0), (.1, 0, 0), (.1, .15, 0), (.1, .15, .15)]
    expected = _stock_step(env, system, xyz, "mixed")
    context, integrator = _context(env, system, xyz)
    _check_first(env, expected, context, integrator)
    integrator.step(80)
    _check_bonds(env, system, _snapshot(env, context)[0], "mixed")


def test_ccma_npt(monkeypatch, barostat):
    env = _environment(monkeypatch)
    system, xyz = _constrained_system(env, 4)
    bond = env.mm.HarmonicBondForce()
    bond.setUsesPeriodicBoundaryConditions(True)
    bond.addBond(0, 1, .1, 100.)
    system.addForce(bond)
    module = env.nv if barostat == "plugin" else env.mm
    piston = module.MonteCarloBarostat(1., 300., 5)
    piston.setRandomNumberSeed(733)
    system.addForce(piston)
    context, integrator = _context(env, system, xyz, friction=1.)
    volume = context.getState().getPeriodicBoxVolume()
    integrator.step(140)
    assert context.getState().getPeriodicBoxVolume() != volume
    assert integrator.getWholeStepGraphReplayCount() > 0
    state = _snapshot(env, context)
    assert state[5] == 140
    _check_bonds(env, system, state[0], "mixed")


def _compare(env, reference, candidate):
    # Match the fork's accuracy test. The denominator floor gives a defined
    # absolute test for a vanishing energy (kJ/mol) or force (kJ/mol/nm).
    np = env.np
    assert abs(candidate[3][0] - reference[3][0]) <= 1e-4 * max(1, abs(reference[3][0]))
    rmse = np.sqrt(np.mean(np.square(candidate[2] - reference[2])))
    assert rmse <= 1e-3 * max(1, np.sqrt(np.mean(np.square(reference[2]))))


def test_nonbonded(monkeypatch, method, record_property):
    env = _environment(monkeypatch)
    mm = env.mm
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in env.np.eye(3) * 4))
    force = mm.NonbondedForce()
    force.setNonbondedMethod(getattr(force, method))
    force.setCutoffDistance(.95)
    force.setEwaldErrorTolerance(5e-4)
    force.setUseDispersionCorrection(method == "PME")
    force.setExceptionsUsePeriodicBoundaryConditions(True)
    force.addGlobalParameter("coupling", .2)
    force.setForceGroup(3)
    xyz = env.np.array(list(itertools.product((.15, .85, 1.6, 2.35, 3.65), repeat=3)))
    xyz += env.np.random.default_rng(149).uniform(-.01, .01, xyz.shape)
    for i in range(len(xyz)):
        system.addParticle(12)
        force.addParticle(.04 * (-1)**i, .26, .15)
    force.addParticleParameterOffset("coupling", 3, .02, .015, .03)
    pair = force.addException(0, 4, -.0005, .25, .04)  # across a periodic face
    force.addExceptionParameterOffset("coupling", pair, .0002, .01, .01)
    force.addException(1, 2, 0., .3, 0.)
    system.addForce(force)
    candidate = mm.XmlSerializer.clone(system)
    conversion = env.cupo.apply_cupotential(candidate)
    assert conversion["forces"][0]["splitting"] == "Ewald"
    stock, stock_integrator = _context(env, system, xyz, backend="openmm")
    context, integrator = _context(env, candidate, xyz, backend="openmm")
    row = conversion["forces"][0]
    assert isinstance(candidate.getForce(row["new_index"]), env.nv.NonbondedForce)
    if method == "LJPME":
        retained = candidate.getForce(row["lj_index"])
        assert type(retained) is mm.NonbondedForce
        assert retained.getNonbondedMethod() == mm.NonbondedForce.LJPME
        grid = force.getLJPMEParametersInContext(stock)
        assert grid == retained.getLJPMEParametersInContext(context)
        record_property("dispersion_grid", json.dumps(list(grid[1:])))
    record_property("conversion", json.dumps(row))
    for coupling in (.2, .8):
        for current in (stock, context):
            current.setParameter("coupling", coupling)
        _compare(env, _snapshot(env, stock), _snapshot(env, context))
    report = env.cupo.runtime_report(context)
    assert report["forces"][0]["evaluations"] >= 2
    record_property("runtime", json.dumps(report))


def test_combined_graph(monkeypatch, graph, record_property):
    env = _environment(monkeypatch, graph)
    from openmm_uma import UmaForce, load_cuda_plugin
    from examples.simulation import make_system, ML_ATOMS
    from benchmarks.accuracy import snapshot, compare, validate_errors, verify_selection
    load_cuda_plugin()
    fixture = os.environ["NETERO_GPU_FIXTURE"]
    kwargs = dict(mixed=True, graph=graph)
    _, baseline, xyz = make_system(fixture, mm_backend="openmm", **kwargs)
    _, candidate, positions = make_system(fixture, mm_backend="cupotential", **kwargs)
    stock, original = _context(env, baseline, xyz, backend="openmm")
    context, integrator = _context(env, candidate, positions)
    cpu = env.mm.Context(baseline, env.mm.VerletIntegrator(.0001),
                         env.mm.Platform.getPlatformByName("Reference"))
    limits = json.loads((Path(__file__).resolve().parents[2] / "acceptance.json").read_text())
    for system in (baseline, candidate):
        verify_selection(system, 5, ML_ATOMS, baseline=False)
    checks = []
    for steps in (0, 112):
        if steps:
            integrator.step(steps)
        # Compare the CUDA ML group to Reference and the residual MM and total
        # to the stock CUDA System at the candidate's current coordinates.
        positions = context.getState(getPositions=True).getPositions()
        stock.setPositions(positions)
        cpu.setPositions(positions)
        errors = compare(snapshot(context, 5, ML_ATOMS), snapshot(cpu, 5, ML_ATOMS),
                         snapshot(stock, 5, ML_ATOMS))
        assert validate_errors(dict(mixed=True, math_mode="fp32", **errors), limits)
        checks.append(errors)
    record_property("split_accuracy", json.dumps(checks))
    report = env.cupo.runtime_report(context)
    assert report["whole_captures"] == report["whole_replays"] == 0
    counts = [r for r in report["forces"] if "evaluations" in r]
    assert counts and all(r["evaluations"] >= 112 for r in counts)
    assert all((r["replays"] > 0) == graph and (r["captures"] > 0) == graph for r in counts)
    force, = (UmaForce.cast(f) for f in candidate.getForces() if UmaForce.isinstance(f))
    report["uma_replays"] = force.getGraphReplays(context)
    assert (report["uma_replays"] > 0) == graph
    record_property("runtime", json.dumps(report))
