"""CPU integration suite against an installed wheel and the standalone C++ evaluator."""

import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

# The host runner sets this before Python starts. Fail closed before any import
# that would cause OpenMM to auto-load its default platform plugins.
if not os.getenv("OPENMM_PLUGIN_DIR") or any(Path(os.environ["OPENMM_PLUGIN_DIR"]).iterdir()):
    raise RuntimeError("Set OPENMM_PLUGIN_DIR to an empty directory for Reference-only tests")

import numpy as np
import openmm as mm
from ase import units as ase_units
from openmm import app, unit
from openmm_uma import MLPotential, UmaForce
from examples.simulation import ML_ATOMS, make_system, water_input

MODEL = Path(os.environ["NETERO_TEST_MODEL"]).resolve(strict=True)
EVAL = Path(os.environ.get("NETERO_EVAL", "build/core/tests/native/uma_eval")).resolve(strict=True)
OPTIONS = dict(task="omol", charge=0, spin=1)
REFERENCE = mm.Platform.getPlatformByName("Reference")
KJ = unit.kilojoules_per_mole
NM = unit.nanometers
EV = 1.0 / (ase_units.kJ / ase_units.mol)


def native(positions, box=None, *, z="8,1,1,8,1,1", task="omol", charge=0, spin=1):
    """Cross the process boundary to avoid the plugin's gather/scatter and scaling."""
    values = np.asarray(positions.value_in_unit(unit.angstrom)).ravel().tolist()
    if box is not None:
        values.extend(np.asarray(box.value_in_unit(unit.angstrom)).ravel().tolist())
    proc = subprocess.run(
        [EVAL, MODEL, z, task, str(charge), str(spin)],
        input=" ".join(map(str, values)) + "\n", capture_output=True, text=True, check=True)
    result = json.loads(proc.stdout)
    return (result["energy"] * EV, np.reshape(result["forces"], (-1, 3)) * (10 * EV),
            result["edges"])


def context_for(system, positions):
    ctx = mm.Context(system, mm.VerletIntegrator(0.0001), REFERENCE)
    ctx.setPositions(positions)
    ctx.computeVirtualSites()
    return ctx


def evaluate(context, groups=-1):
    state = context.getState(getForces=True, getEnergy=True, groups=groups)
    return (state.getPotentialEnergy().value_in_unit(KJ),
            state.getForces(asNumpy=True).value_in_unit(KJ / NM))


def uma(system):
    force, = [UmaForce.cast(f) for f in system.getForces() if UmaForce.isinstance(f)]
    return force


def nonbonded(system):
    force, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return force


class TestNativeForce(unittest.TestCase):
    def setUp(self):
        self.potential = MLPotential("uma", checkpoint=MODEL)
        self.top, _, self.pos = water_input(False)

    def test_ase_units_signed_forces_and_independent_request_flags(self):
        system = self.potential.createSystem(self.top, **OPTIONS, forceGroup=31)
        context = context_for(system, self.pos)
        expected_e, expected_f, edges = native(self.pos)
        energy, forces = evaluate(context)
        self.assertGreater(np.abs(expected_f).max(), 0)
        self.assertAlmostEqual(energy, expected_e, places=9)
        np.testing.assert_allclose(forces, expected_f, rtol=1e-12, atol=1e-10)
        self.assertEqual(uma(system).getBackend(), "cublaslt")
        self.assertEqual(uma(system).getMathMode(), "fp32")
        self.assertEqual(uma(system).getChunkSize(), 4096)
        self.assertEqual(uma(system).getGeometryCacheMiB(), 256)
        self.assertEqual(uma(system).getHostSyncCount(context), 0)
        self.assertEqual(uma(system).getFallbackCount(context), 0)
        self.assertEqual(uma(system).getSeparateBiasCount(context), 0)
        self.assertEqual(uma(system).getGeometryCacheBytes(context), 0)
        self.assertEqual(uma(system).getEdgeCount(context), edges)
        self.assertEqual(uma(system).getEdgeCheckpointing(context), "recompute_per_chunk")
        self.assertIn("ozaki_plans=0", uma(system).getGemmPlanSummary(context))
        self.assertEqual(uma(system).getGraphCaptures(context), 0)
        self.assertEqual(uma(system).getGraphReplays(context), 0)
        self.assertEqual(uma(system).getReorderedParticleCount(context), 0)
        state = context.getState(getEnergy=True, groups={31})
        self.assertEqual(state.getPotentialEnergy().value_in_unit(KJ), energy)
        state = context.getState(getForces=True)
        np.testing.assert_array_equal(state.getForces(asNumpy=True).value_in_unit(KJ / NM), forces)
        e0, f0 = evaluate(context, {0})
        self.assertEqual(e0, 0)
        np.testing.assert_array_equal(f0, 0)
        np.testing.assert_array_equal(evaluate(context)[1], forces)

    def test_registered_model_and_existing_ase_model_are_distinct(self):
        from openmmml import MLPotential as RegisteredPotential
        from openmmml.models.asepotential import ASEPotentialImpl

        self.assertIsInstance(RegisteredPotential("ase")._impl, ASEPotentialImpl)
        potential = RegisteredPotential("netero-uma", checkpoint=MODEL)
        direct = self.potential.createSystem(self.top, **OPTIONS, geometry_cache_mib=0)
        registered = potential.createSystem(self.top, **OPTIONS, geometry_cache_mib=0)
        self.assertEqual(uma(direct).getGeometryCacheMiB(), 0)
        self.assertEqual(mm.XmlSerializer.serialize(registered), mm.XmlSerializer.serialize(direct))

    def test_xml_round_trip_and_model_replaced_on_disk(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "model.numa")
            path.write_bytes(MODEL.read_bytes())
            potential = MLPotential("uma", checkpoint=path)
            system = potential.createSystem(self.top, **OPTIONS, forceGroup=17,
                                            backend="cutlass", graph=False, chunk_size=1024,
                                            geometry_cache_mib=31)
            uma(system).setName("water ML")
            xml = mm.XmlSerializer.serialize(system)
            restored = mm.XmlSerializer.deserialize(xml)
            self.assertEqual(mm.XmlSerializer.serialize(restored), xml)
            self.assertEqual(uma(restored).getModelSha256(), hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(uma(restored).getName(), "water ML")
            self.assertEqual(uma(restored).getForceGroup(), 17)
            self.assertFalse(uma(restored).getUseGraph())
            self.assertEqual(uma(restored).getBackend(), "cutlass")
            self.assertEqual(uma(restored).getMathMode(), "fp32")
            self.assertEqual(uma(restored).getChunkSize(), 1024)
            self.assertEqual(uma(restored).getGeometryCacheMiB(), 31)
            self.assertEqual(evaluate(context_for(system, self.pos))[0],
                             evaluate(context_for(restored, self.pos))[0])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(Exception, "SHA-256 mismatch"):
                context_for(restored, self.pos)

    def test_xml_v2_uses_default_budget_for_previous_versions(self):
        system = self.potential.createSystem(self.top, **OPTIONS, geometry_cache_mib=0)
        tree = ElementTree.fromstring(mm.XmlSerializer.serialize(system))
        node = tree.find(".//Force[@type='NeteroUmaForce']")
        self.assertEqual(node.attrib["version"], "2")
        self.assertEqual(node.attrib.pop("geometryCacheMiB"), "0")
        restored = mm.XmlSerializer.deserialize(ElementTree.tostring(tree, encoding="unicode"))
        self.assertEqual(uma(restored).getGeometryCacheMiB(), 256)
        self.assertEqual(evaluate(context_for(system, self.pos))[0],
                         evaluate(context_for(restored, self.pos))[0])
        for value in ("-1", "2.5", "bogus", str(2**31)):
            node.set("geometryCacheMiB", value)
            with self.subTest(value=value), self.assertRaisesRegex(Exception, "geometry cache"):
                mm.XmlSerializer.deserialize(ElementTree.tostring(tree, encoding="unicode"))

    def test_geometry_budget_domain(self):
        for value in (-1, 2**31, True, 1.5, "256"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "geometry_cache_mib"):
                self.potential.createSystem(self.top, **OPTIONS, geometry_cache_mib=value)
        maximum = self.potential.createSystem(self.top, **OPTIONS, geometry_cache_mib=np.int64(2**31-1))
        self.assertEqual(uma(maximum).getGeometryCacheMiB(), 2**31-1)

    @patch.dict(os.environ, NETERO_RECOMPUTE="0")
    def test_geometry_metrics_are_isolated_per_context_and_evaluation(self):
        top = app.Topology()
        residue = top.addResidue("ML", top.addChain())
        for i in range(24):
            top.addAtom(f"C{i}", app.element.carbon, residue)
        x = np.random.default_rng(390).uniform(0, .25, (24, 3))
        system = self.potential.createSystem(top, **OPTIONS, chunk_size=512, geometry_cache_mib=1)
        force = uma(system)
        # Verlet's kinetic energy also requests forces. A custom integrator
        # with its default kinetic expression exercises true energy-only work.
        ctx = mm.Context(system, mm.CustomIntegrator(0.0001), REFERENCE)
        ctx.setPositions(x)
        other = context_for(system, x)
        evaluate(ctx)
        self.assertEqual(force.getEdgeCount(ctx), 552)
        self.assertTrue(0 < force.getGeometryCacheBytes(ctx) <= 2**20)
        self.assertEqual(force.getGeometryCachedChunks(ctx), 2)
        self.assertEqual(force.getGeometryBuildCount(ctx), 2)
        reuses = force.getGeometryReuseCount(ctx)
        self.assertGreater(reuses, 0)
        self.assertEqual(force.getGeometryCacheBytes(other), 0)
        self.assertEqual(force.getGeometryBuildCount(other), 0)
        other.setPositions(np.arange(24)[:, None] * np.array([[1., 0, 0]]))
        evaluate(other)
        self.assertEqual(force.getGeometryCachedChunks(other), 0)
        self.assertEqual(force.getGeometryReuseCount(other), 0)
        self.assertEqual(force.getGeometryReuseCount(ctx), reuses)
        ctx.getState(getEnergy=True)
        self.assertEqual(force.getGeometryBuildCount(ctx), 2)
        self.assertEqual(2*(force.getGeometryReuseCount(ctx)+2), reuses+2)

    def test_multiple_contexts_reinitialization_and_checkpoint_replay(self):
        system = self.potential.createSystem(self.top, **OPTIONS)
        first = app.Simulation(self.top, system, mm.VerletIntegrator(0.0001), REFERENCE)
        first.context.setPositions(self.pos)
        e0, f0 = evaluate(first.context)
        other_pos = np.asarray(self.pos.value_in_unit(NM)).copy()
        other_pos[0, 0] += 0.05
        other = context_for(system, other_pos * NM)
        self.assertFalse(np.array_equal(evaluate(other)[1], f0))
        del other
        first.context.reinitialize(preserveState=True)
        self.assertEqual(evaluate(first.context)[0], e0)
        first.step(2)
        snapshot = first.context.createCheckpoint()
        first.step(2)
        restarted = app.Simulation(self.top, system, mm.VerletIntegrator(0.0001), REFERENCE)
        restarted.context.loadCheckpoint(snapshot)
        restarted.step(2)
        self.assertEqual(restarted.currentStep, 4)
        np.testing.assert_array_equal(evaluate(restarted.context)[1], evaluate(first.context)[1])

    def test_old_binary_and_xml_versions_require_reconversion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "model.numa")
            path.write_bytes(b"NETUMA01" + bytes(128))
            with self.assertRaisesRegex(ValueError, "NETUMA02"):
                MLPotential("uma", checkpoint=path)
        system = self.potential.createSystem(self.top, **OPTIONS)
        tree = ElementTree.fromstring(mm.XmlSerializer.serialize(system))
        node = tree.find(".//Force[@type='NeteroUmaForce']")
        self.assertEqual(node.attrib["version"], "2")
        node.set("version", "1")
        with self.assertRaisesRegex(Exception, "XML version"):
            mm.XmlSerializer.deserialize(ElementTree.tostring(tree, encoding="unicode"))

    def test_same_model_reused_for_different_compositions_and_conditions(self):
        water = self.potential.createSystem(self.top, **OPTIONS)
        ctx = context_for(water, self.pos)
        expected = evaluate(ctx)
        # Substitution, deletion and independent overrides must not mutate
        # another Context's fused experts, task head or atomic offsets.
        fragment = app.Modeller(self.top, self.pos)
        fragment.delete([list(fragment.topology.residues())[1]])
        list(fragment.topology.atoms())[0].element = app.element.carbon
        for task, charge, spin in (("omol", 1, 2), ("omat", 0, 0)):
            opts = dict(task=task, charge=charge, spin=spin)
            system = self.potential.createSystem(fragment.topology, **opts)
            self.assertEqual(uma(water).getModelSha256(), uma(system).getModelSha256())
            other = context_for(system, fragment.positions)
            e, f, _ = native(fragment.positions, z="6,1,1", **opts)
            for _ in range(2):
                actual = evaluate(other)
                self.assertAlmostEqual(actual[0], e, places=9)
                np.testing.assert_allclose(actual[1], f, rtol=1e-12, atol=1e-10)
                restored = evaluate(ctx)
                self.assertEqual(restored[0], expected[0])
                np.testing.assert_array_equal(restored[1], expected[1])

    def test_invalid_selection_conditions_and_precision_options(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            top, system, _ = water_input(True)
            self.potential.createMixedSystem(top, system, [0, 0], **OPTIONS)
        for invalid, message in ((dict(backend="unregistered"), "backend"),
                                 (dict(charge=-101), "charge"), (dict(spin=101), "spin"),
                                 (dict(chunk_size=513), "chunk"), (dict(chunk_size=8192), "chunk"),
                                 (dict(math_mode="fp16"), "math mode"),
                                 (dict(math_mode="tf32", backend="custom"), "cublaslt"),
                                 (dict(math_mode="tf32", backend="cutlass"), "cublaslt"),
                                 (dict(math_mode="ozaki", backend="custom"), "cublaslt"),
                                 (dict(math_mode="ozaki", backend="cutlass"), "cublaslt")):
            with self.subTest(options=invalid), self.assertRaisesRegex(RuntimeError, message):
                self.potential.createSystem(self.top, **dict(OPTIONS, **invalid))

    def test_explicit_tf32_serializes_but_cannot_fall_back_to_reference(self):
        for mode in ("tf32", "ozaki"):
            with self.subTest(mode=mode):
                system = self.potential.createSystem(self.top, **OPTIONS, math_mode=mode, chunk_size=512)
                restored = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
                self.assertEqual(uma(restored).getMathMode(), mode)
                self.assertEqual(uma(restored).getChunkSize(), 512)
                with self.assertRaisesRegex(Exception, "requires CUDA"):
                    context_for(restored, self.pos)

    def test_installed_wheel_has_no_development_checkout_dependency(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("NETERO_")}
        env["PYTHONPATH"] = str(Path(sys.modules["openmm_uma"].__file__).resolve().parents[1])
        code = """
import importlib.util
import sys
from unittest.mock import patch
with patch("subprocess.check_output", side_effect=AssertionError("unexpected subprocess")):
    import openmm_uma
    assert importlib.util.find_spec("openmm_uma.approval") is None
    potential = openmm_uma.MLPotential("uma", checkpoint=sys.argv[1])
    assert "openmm" not in sys.modules
    from openmm_uma import cupotential
    with patch.object(cupotential, "find_spec", return_value=None):
        try:
            cupotential._load()
        except RuntimeError as exc:
            assert "Install the wheel built from ytworks" in str(exc), exc
        else:
            raise AssertionError("missing plugin accepted")
    assert "nv_openmm_plugin" not in sys.modules
"""
        with tempfile.TemporaryDirectory() as cwd:
            subprocess.run([sys.executable, "-Ps", "-c", code, MODEL], check=True, env=env, cwd=cwd)


class TestMechanicalEmbedding(unittest.TestCase):
    def setUp(self):
        self.potential = MLPotential("uma", checkpoint=MODEL)
        self.top, self.mm, self.pos = water_input(True)

    def build(self, atoms=ML_ATOMS, **options):
        return self.potential.createMixedSystem(self.top, self.mm, atoms, forceGroup=5,
                                                **OPTIONS, **options)

    def test_geometry_budget_reaches_mixed_force(self):
        for mib in (0, 17):
            with self.subTest(mib=mib):
                system = self.build(mlLongRange=False, geometry_cache_mib=mib)
                self.assertEqual(uma(system).getGeometryCacheMiB(), mib)

    def add_mm_site(self):
        # Transfer the MM oxygen's charge to a massless three-parent site,
        # keeping the site out of the selected water molecules.
        site = self.top.addAtom("M", None, list(self.top.residues())[-1])
        i = self.mm.addParticle(0)
        self.assertEqual(site.index, i)
        self.mm.setVirtualSite(i, mm.ThreeParticleAverageSite(6, 7, 8, 0.8, 0.1, 0.1))
        nb = nonbonded(self.mm)
        charge, sigma, epsilon = nb.getParticleParameters(6)
        nb.setParticleParameters(6, 0, sigma, epsilon)
        nb.addParticle(charge, 1, 0)
        for j in (6, 7, 8):
            nb.addException(i, j, 0, 1, 0)
        return site

    def test_mm_virtual_site_survives_native_and_ase_split_with_link(self):
        from ase.calculators.lj import LennardJones
        from openmmml import MLPotential as RegisteredPotential
        from openmm_uma.ml import fix_link_pme

        site = self.add_mm_site()
        source = mm.XmlSerializer.serialize(self.mm)
        atoms = [0, 1, 2, 3, 4]
        native_info = self.build(atoms, mlLongRange=True, returnInfo=True)
        from openmm_uma.api import split_with_virtual_sites

        ase_info = split_with_virtual_sites(RegisteredPotential("ase"), self.top, self.mm,
                                            atoms, mlLongRange=True, forceGroup=5,
                                            returnInfo=True, calculator=LennardJones())
        fix_link_pme(ase_info["system"])
        self.assertIsNone(site.element)
        self.assertEqual(self.top.getNumAtoms(), 10)
        self.assertEqual(mm.XmlSerializer.serialize(self.mm), source)
        expected = atoms + [10]
        force = uma(native_info["system"])
        self.assertEqual([force.getParticle(i) for i in range(6)], expected)
        ase_force, = [f for f in ase_info["system"].getForces() if isinstance(f, mm.PythonForce)]
        self.assertEqual(list(ase_force.getParticles()), expected)
        positions = np.vstack([self.pos.value_in_unit(NM), np.zeros((2, 3))])
        residuals = []
        for info in (native_info, ase_info):
            system = info["system"]
            mapped = info["oldToNew"][site.index]
            self.assertTrue(system.isVirtualSite(mapped))
            self.assertIsNone(list(info["topology"].atoms())[mapped].element)
            self.assertEqual(list(info["topology"].atoms())[10].element, app.element.hydrogen)
            self.assertEqual(nonbonded(system).getParticleParameters(mapped),
                             nonbonded(self.mm).getParticleParameters(site.index))
            ctx = context_for(system, positions * NM)
            actual = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(NM)
            np.testing.assert_allclose(actual[mapped], np.array([0.8, 0.1, 0.1]) @ positions[6:9])
            self.assertTrue(np.isfinite(evaluate(ctx)[0]))
            residuals.append(evaluate(ctx, {0}))
        self.assertAlmostEqual(residuals[0][0], residuals[1][0], places=10)
        np.testing.assert_allclose(residuals[0][1], residuals[1][1], atol=1e-10)

    def test_elementless_mm_particle_must_be_a_virtual_site(self):
        list(self.top.atoms())[3].element = None
        with self.assertRaisesRegex(ValueError, "MM virtual site"):
            self.build(mlLongRange=False)

    def test_elementless_site_cannot_be_an_ml_atom_or_a_link_endpoint(self):
        site = self.add_mm_site()
        with self.assertRaisesRegex(ValueError, "MM virtual site"):
            self.build([0, 1, 2, 3, 4, 5, site.index], mlLongRange=False)
        self.top.addBond(list(self.top.atoms())[0], site)
        with self.assertRaisesRegex(ValueError, "link"):
            self.build([0, 1, 2, 3, 4, 5], mlLongRange=False)

    def test_noncontiguous_selection_no_double_counting_cross_14_and_offsets(self):
        # Test both a replaced ML 1-4 and a surviving ML-MM 1-4, with particle
        # and exception offsets applied at a non-default global parameter.
        nb = nonbonded(self.mm)
        nb.addException(0, 6, 0.21, 0.28, 0.31)
        cross = nb.addException(0, 3, 0.27, 0.29, 0.37)
        nb.addGlobalParameter("offset", 0)
        nb.addExceptionParameterOffset("offset", cross, 0.1, 0.02, 0.05)
        nb.addParticleParameterOffset("offset", 3, 0.05, 0.03, 0.0)
        source = mm.XmlSerializer.serialize(self.mm)
        mixed = self.build(mlLongRange=False)
        self.assertEqual(mm.XmlSerializer.serialize(self.mm), source)
        self.assertEqual([uma(mixed).getParticle(i) for i in range(6)], ML_ATOMS)
        self.assertTrue(nonbonded(mixed).getExceptionsUsePeriodicBoundaryConditions())
        self.assertEqual(mixed.getNumConstraints(), 3)
        self.assertEqual(self.build(mlLongRange=False, removeConstraints=False).getNumConstraints(), 9)
        # Independent residual-MM control for rigid waters with all intramolecular
        # bonded terms constrained and thus no bonded energies to remove.
        residual = mm.XmlSerializer.deserialize(source)
        mm_nb = nonbonded(residual)
        for i, j in itertools.combinations(ML_ATOMS, 2):
            mm_nb.addException(i, j, 0, 1, 0, True)
        ref = context_for(residual, self.pos)
        ctx = context_for(mixed, self.pos)
        ref.setParameter("offset", 0.33)
        ctx.setParameter("offset", 0.33)
        e_mm, f_mm = evaluate(ref)
        ml_pos = [self.pos[i].value_in_unit(NM) for i in ML_ATOMS] * NM
        e_ml, f_ml, edges = native(ml_pos, self.top.getPeriodicBoxVectors())
        e, f = evaluate(ctx)
        self.assertEqual(uma(mixed).getEdgeCount(ctx), edges)
        self.assertAlmostEqual(e, e_mm + e_ml, places=8)
        f_mm[ML_ATOMS] += f_ml
        np.testing.assert_allclose(f, f_mm, atol=1e-8, rtol=1e-11)
        self.assertAlmostEqual(evaluate(ctx, {5})[0], e_ml, places=9)

    def test_ml_ml_exception_offset_zeroed_while_ml_mm_offset_survives(self):
        for ml_long_range in (False, True):
            with self.subTest(mlLongRange=ml_long_range):
                top, mm_dyn, pos = water_input(True)
                nb = nonbonded(mm_dyn)
                e_ml = nb.addException(0, 6, 0.21, 0.28, 0.31)
                e_cross = nb.addException(0, 3, 0.27, 0.29, 0.37)
                nb.addGlobalParameter("offset", 0.0)
                nb.addExceptionParameterOffset("offset", e_ml, 0.1, 0.0, 0.0)
                nb.addExceptionParameterOffset("offset", e_cross, 0.1, 0.02, 0.05)

                _, mm_pre, _ = water_input(True)
                nb_pre = nonbonded(mm_pre)
                nb_pre.addException(0, 6, 0.21 + 0.33 * 0.1, 0.28, 0.31)
                nb_pre.addException(0, 3, 0.27 + 0.33 * 0.1, 0.29 + 0.33 * 0.02, 0.37 + 0.33 * 0.05)

                sys_dyn = self.potential.createMixedSystem(
                    top, mm_dyn, ML_ATOMS, forceGroup=5, mlLongRange=ml_long_range, **OPTIONS
                )
                sys_pre = self.potential.createMixedSystem(
                    top, mm_pre, ML_ATOMS, forceGroup=5, mlLongRange=ml_long_range, **OPTIONS
                )
                ctx_dyn = context_for(sys_dyn, pos)
                ctx_dyn.setParameter("offset", 0.33)
                ctx_pre = context_for(sys_pre, pos)
                for groups in ({0}, -1):
                    e_dyn, f_dyn = evaluate(ctx_dyn, groups)
                    e_pre, f_pre = evaluate(ctx_pre, groups)
                    self.assertAlmostEqual(e_dyn, e_pre, places=8)
                    np.testing.assert_allclose(f_dyn, f_pre, atol=1e-8, rtol=1e-11)

    def test_ml_particle_charge_offset_tracks_pme_subtraction(self):
        for ml_long_range in (False, True):
            with self.subTest(mlLongRange=ml_long_range):
                top, mm_dyn, pos = water_input(True)
                nb = nonbonded(mm_dyn)
                nb.addGlobalParameter("offset", 0.0)
                nb.addParticleParameterOffset("offset", 0, 0.1, 0.0, 0.0)
                nb.addParticleParameterOffset("offset", 6, -0.1, 0.0, 0.0)

                _, mm_pre, _ = water_input(True)
                nb_pre = nonbonded(mm_pre)
                for idx, dq in ((0, 0.1), (6, -0.1)):
                    q, s, e = nb_pre.getParticleParameters(idx)
                    nb_pre.setParticleParameters(idx, q + dq * unit.elementary_charge, s, e)

                sys_dyn = self.potential.createMixedSystem(
                    top, mm_dyn, ML_ATOMS, forceGroup=5, mlLongRange=ml_long_range, **OPTIONS
                )
                sys_pre = self.potential.createMixedSystem(
                    top, mm_pre, ML_ATOMS, forceGroup=5, mlLongRange=ml_long_range, **OPTIONS
                )
                ctx_dyn = context_for(sys_dyn, pos)
                ctx_dyn.setParameter("offset", 1.0)
                ctx_pre = context_for(sys_pre, pos)
                for groups in ({0}, -1):
                    e_dyn, f_dyn = evaluate(ctx_dyn, groups)
                    e_pre, f_pre = evaluate(ctx_pre, groups)
                    self.assertAlmostEqual(e_dyn, e_pre, places=8)
                    np.testing.assert_allclose(f_dyn, f_pre, atol=1e-8, rtol=1e-11)

    def test_periodic_ml_long_range_and_link_atom_projection(self):
        with self.assertRaisesRegex(ValueError, "mlLongRange"):
            self.build()
        long_range = self.build(mlLongRange=True)
        cv, = [f for f in long_range.getForces() if isinstance(f, mm.CustomCVForce)]
        self.assertEqual(cv.getEnergyFunction(), "-excludeForce")
        self.assertEqual(cv.getCollectiveVariable(0).getNonbondedMethod(), mm.NonbondedForce.PME)
        info = self.build(ML_ATOMS[:-1], mlLongRange=False, returnInfo=True,
                          linkAtomDistances=[(6, 8, 0.087 * NM)])
        system = info["system"]
        self.assertEqual(info["oldToNew"], list(range(9)))
        self.assertEqual(info["topology"].getNumAtoms(), 10)
        self.assertEqual(uma(system).getParticle(5), 9)
        self.assertTrue(system.isVirtualSite(9))
        positions = np.vstack([self.pos.value_in_unit(NM), np.zeros(3)])
        ctx = context_for(system, positions * NM)
        _, actual = evaluate(ctx, {5})
        xyz = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(NM)
        _, forces, _ = native(xyz[ML_ATOMS[:-1]+[9]] * NM, self.top.getPeriodicBoxVectors())
        # For cap = O + d * normalize(H - O), the H Jacobian projects onto
        # directions perpendicular to the original O-H bond.
        bond = xyz[8] - xyz[6]
        distance = np.linalg.norm(bond)
        u = bond / distance
        f_h = 0.087 / distance * (forces[-1] - u * np.dot(u, forces[-1]))
        np.testing.assert_allclose(actual[8], f_h, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(actual[6], forces[3] + forces[-1] - f_h, rtol=1e-10, atol=1e-9)

    def test_pme_subtraction_covers_neutral_link_site(self):
        system = self.build(ML_ATOMS[:-1], mlLongRange=True)
        cv, = [f for f in system.getForces() if isinstance(f, mm.CustomCVForce)]
        correction = cv.getCollectiveVariable(0)
        self.assertEqual(correction.getNumParticles(), system.getNumParticles())
        self.assertEqual(correction.getParticleParameters(9)[0].value_in_unit(unit.elementary_charge), 0)
        positions = np.vstack([self.pos.value_in_unit(NM), np.zeros(3)])
        ctx = context_for(system, positions * NM)
        self.assertTrue(np.isfinite(evaluate(ctx)[0]))

    def test_ase_pme_subtraction_pads_only_new_link_sites(self):
        from ase.calculators.lj import LennardJones
        from openmmml import MLPotential as RegisteredPotential

        split = RegisteredPotential("ase").createMixedSystem(
            self.top, self.mm, ML_ATOMS[:-1], calculator=LennardJones(),
            mlLongRange=True, returnInfo=True)
        system = split["system"]
        cv, = [f for f in system.getForces() if isinstance(f, mm.CustomCVForce)]
        correction = cv.getCollectiveVariable(0)
        self.assertEqual(correction.getNumParticles(), self.mm.getNumParticles())
        self.assertEqual(system.getNumParticles(), self.mm.getNumParticles() + 1)
        from openmm_uma.ml import fix_link_pme

        fix_link_pme(system)
        fix_link_pme(system)
        self.assertEqual(correction.getNumParticles(), system.getNumParticles())
        charge, _, epsilon = correction.getParticleParameters(9)
        self.assertEqual(charge.value_in_unit(unit.elementary_charge), 0)
        self.assertEqual(epsilon.value_in_unit(KJ), 0)
        positions = np.vstack([self.pos.value_in_unit(NM), np.zeros(3)])
        self.assertTrue(np.isfinite(evaluate(context_for(system, positions * NM))[0]))

    def test_reject_nonperiodic_uma_on_periodic_mm(self):
        with self.assertRaisesRegex(ValueError, "nonperiodic UMA"):
            self.build(mlLongRange=False, periodic=False)

    def test_direct_force_rejects_nonperiodic_uma_on_periodic_mm(self):
        self.mm.addForce(UmaForce(str(MODEL), [8, 1, 1, 8, 1, 1], ML_ATOMS, "omol", 0, 1, False))
        with self.assertRaisesRegex(Exception, "nonperiodic UMA"):
            context_for(self.mm, self.pos)

    def test_rejected_triclinic_box_trial_and_mixed_simulation_step(self):
        top, system, pos = make_system(MODEL)
        simulation = app.Simulation(top, system, mm.VerletIntegrator(0.0001), REFERENCE)
        ctx = simulation.context
        ctx.setPositions(pos)
        original = ctx.createCheckpoint()
        e0, f0 = evaluate(ctx)
        ctx.setPeriodicBoxVectors(mm.Vec3(3.7, 0, 0), mm.Vec3(0.3, 3.9, 0), mm.Vec3(-0.3, 0.1, 4))
        ctx.setPositions(np.asarray(pos.value_in_unit(NM)) * 1.04 * NM)
        self.assertNotEqual(evaluate(ctx)[0], e0)
        ctx.loadCheckpoint(original)
        e, f = evaluate(ctx)
        self.assertAlmostEqual(e, e0, places=9)
        np.testing.assert_allclose(f, f0, atol=1e-9, rtol=1e-12)
        simulation.step(2)
        self.assertEqual(simulation.currentStep, 2)
        self.assertTrue(np.isfinite(evaluate(ctx)[1]).all())


if __name__ == "__main__":
    unittest.main()
