"""Reference-only validation of the example and the frozen benchmark inputs."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if not os.getenv("OPENMM_PLUGIN_DIR") or any(Path(os.environ["OPENMM_PLUGIN_DIR"]).iterdir()):
    raise RuntimeError("Set OPENMM_PLUGIN_DIR to an empty directory for Reference-only tests")

import numpy as np
import openmm as mm
from openmm import app, unit
from openmm_uma import UmaForce

from benchmarks.accuracy import snapshot, verify_selection
from benchmarks.manifest import load, sha
from benchmarks.prepare_solvated import prepare
from benchmarks.runner import integrator_for
from examples.solvated import CASES, ML_GROUP, load_case, make_system
from tools.uma import SOURCE

INPUTS = Path(os.getenv("NETERO_SOLVATED_INPUTS", "build/solvated"))


class InputTests(unittest.TestCase):
    def test_benchmark_callback_excludes_model_from_pickle(self):
        from ase.calculators.emt import EMT
        from openmmml import MLPotential
        from benchmarks.runner import live_calculator

        # Exercise real ASE and OpenMM serialization with a small, picklable model.
        class Payload:
            visited = False

            def __reduce__(self):
                self.visited = True
                return (int, (0,))

        top = app.PDBFile("examples/water.pdb")
        calculator = live_calculator(EMT)
        calculator.payload = Payload()
        system = MLPotential("ase").createSystem(top.topology, calculator=calculator)
        self.assertFalse(calculator.payload.visited)
        ctx = mm.Context(system, mm.VerletIntegrator(0.0001), mm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(top.positions)
        state = ctx.getState(getEnergy=True, getForces=True)
        self.assertTrue(np.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)))
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole/unit.nanometer)
        self.assertTrue(np.all(np.isfinite(forces)))

    def test_require_periodic_exceptions_and_neutral_mm_environment(self):
        from examples.simulation import water_input
        from examples.solvated import _check_solvent

        top, system, _ = water_input(True)
        nb, = (f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        _check_solvent("ligand", top, system, [])
        nb.setExceptionsUsePeriodicBoundaryConditions(False)
        with self.assertRaisesRegex(ValueError, "PME"):
            _check_solvent("ligand", top, system, [])
        nb.setExceptionsUsePeriodicBoundaryConditions(True)
        _, sigma, epsilon = nb.getParticleParameters(0)
        nb.setParticleParameters(0, 0, sigma, epsilon)
        with self.assertRaisesRegex(ValueError, "neutral"):
            _check_solvent("ligand", top, system, [])

    def test_exact_box_supersedes_cryst1_tilt_rounding(self):
        from examples.solvated import _restore_cell
        from tools.solvated import cell

        edge = 5.02345
        vectors = cell("complex", edge)
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(*vectors)
        pdb = app.PDBFile("examples/water.pdb")
        pdb.topology.setPeriodicBoxVectors(tuple(mm.Vec3(*v) for v in vectors) * unit.nanometer)
        stream = io.StringIO()
        app.PDBFile.writeFile(pdb.topology, pdb.positions, stream)
        reread = app.PDBFile(io.StringIO(stream.getvalue())).topology
        _restore_cell("complex", reread, system, {"box_nm": vectors, "width_nm": edge})
        np.testing.assert_array_equal(reread.getPeriodicBoxVectors().value_in_unit(unit.nanometer), vectors)
        with self.assertRaisesRegex(ValueError, "cell"):
            _restore_cell("complex", reread, system, {"box_nm": vectors, "width_nm": edge*2})

    def test_refuse_unknown_case_and_incomplete_hashes(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "case"):
                load_case(root, "water")
            folder = Path(root, "ligand")
            folder.mkdir()
            (folder / "metadata.json").write_text(json.dumps({"case": "ligand", "sha256": {}}))
            with self.assertRaisesRegex(ValueError, "hash"):
                load_case(root, "ligand")


class PreparedInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Path(os.environ["NETERO_TEST_MODEL"]).resolve(strict=True)

    def test_both_examples_run_installed_wheel(self):
        for case in CASES:
            run = subprocess.run([sys.executable, "examples/solvated.py", "--case", case,
                                  "--checkpoint", self.model, "--inputs", INPUTS],
                                 text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(f"{case} Reference", run.stdout)
            self.assertIn("step=3", run.stdout)
            self.assertIn("ml_atoms=27", run.stdout)

    def test_initial_solute_separation_matches_manifest(self):
        for case in CASES:
            metadata = json.loads((INPUTS / case / "metadata.json").read_text())
            topology, _, positions, _ = load_case(INPUTS, case)
            residues = list(topology.residues())
            self.assertEqual(metadata["waters"], sum(r.name == "HOH" for r in residues))
            solute = [a.index for a in topology.atoms()
                      if a.residue.name != "HOH" and a.element.symbol not in ("Na", "Cl")]
            self.assertEqual(metadata["solute_atoms"], len(solute))
            xyz = positions.value_in_unit(unit.nanometer)[solute]
            diameter = max(np.linalg.norm(xyz - row, axis=1).max() for row in xyz)
            # The shortest image translation equals width for both cell shapes.
            gap = metadata["width_nm"] - diameter
            self.assertAlmostEqual(metadata["minimum_image_gap_lower_bound_nm"], gap)
            self.assertGreaterEqual(gap, 1.0)

    def test_mixed_xml_round_trip_exclusions_and_additivity(self):
        for case in CASES:
            topology, original, pos, indices = load_case(INPUTS, case)
            xyz = np.load(INPUTS / case / "positions.npy", allow_pickle=False)
            np.testing.assert_array_equal(pos.value_in_unit(unit.angstrom), xyz)
            _, mixed, _ = make_system(self.model, inputs=INPUTS, case=case)
            system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(mixed))
            verify_selection(system, ML_GROUP, indices, baseline=False)
            force, = (UmaForce.cast(f) for f in system.getForces() if UmaForce.isinstance(f))
            self.assertEqual((force.getCharge(), force.getSpin(), force.getTask()), (0, 1, "omol"))
            self.assertTrue(force.usesPeriodicBoundaryConditions())
            self.assertEqual(system.getNumParticles(), topology.getNumAtoms())
            self.assertEqual(system.getDefaultPeriodicBoxVectors(), original.getDefaultPeriodicBoxVectors())
            ml = set(indices)
            for i in range(system.getNumConstraints()):
                a, b, _ = system.getConstraintParameters(i)
                self.assertTrue({a, b}.isdisjoint(ml))
            nb, = (f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
            excluded = set()
            for i in range(nb.getNumExceptions()):
                a, b, q, _, eps = nb.getExceptionParameters(i)
                if a in ml or b in ml:
                    self.assertTrue({a, b} <= ml)
                    self.assertEqual(q.value_in_unit(unit.elementary_charge**2), 0)
                    self.assertEqual(eps.value_in_unit(unit.kilojoules_per_mole), 0)
                    excluded.add(tuple(sorted((a, b))))
            self.assertEqual(len(excluded), 27*26//2)
            ctx = mm.Context(system, mm.VerletIntegrator(0.0001), mm.Platform.getPlatformByName("Reference"))
            ctx.setPositions(pos)
            data = snapshot(ctx, ML_GROUP, indices)
            for field in ("energy", "forces"):
                np.testing.assert_allclose(data["total_" + field],
                                           data["ml_" + field] + data["mm_" + field],
                                           atol=1e-7, rtol=1e-10)
            outside = list(set(range(len(xyz))) - ml)
            np.testing.assert_array_equal(data["ml_forces"][outside], 0)
            self.assertGreater(np.abs(data["mm_forces"][indices]).max(), 0)
            del ctx

    def test_reject_changed_files_wrong_order_and_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "ligand")
            shutil.copytree(INPUTS / "ligand", folder)
            manifest = folder / "metadata.json"
            orig = json.loads(manifest.read_text())
            manifest.write_text(json.dumps(dict(orig, ml_atoms=orig["ml_atoms"][::-1])))
            with self.assertRaisesRegex(ValueError, "8W9"):
                load_case(root, "ligand")
            manifest.write_text(json.dumps(orig))
            path = folder / "positions.npy"
            xyz = np.load(path, allow_pickle=False)
            np.save(path, xyz / 10)
            with self.assertRaisesRegex(ValueError, "hash"):
                load_case(root, "ligand")
            orig["sha256"][path.name] = sha(path)
            manifest.write_text(json.dumps(orig))
            with self.assertRaisesRegex(ValueError, "positions"):
                load_case(root, "ligand")
            np.save(path, xyz)
            orig["sha256"][path.name] = sha(path)
            path = folder / "system.xml"
            system = mm.XmlSerializer.deserialize(path.read_text())
            first = orig["ml_atoms"][0]
            other = next(i for i in range(len(xyz)) if i not in orig["ml_atoms"])
            system.addConstraint(first, other, 0.1)
            path.write_text(mm.XmlSerializer.serialize(system))
            orig["sha256"][path.name] = sha(path)
            manifest.write_text(json.dumps(orig))
            with self.assertRaisesRegex(ValueError, "boundary"):
                load_case(root, "ligand")


class SolvatedManifestTests(unittest.TestCase):
    @staticmethod
    def write_pair(weights, native, *, kind="synthetic", refs=()):
        # Header-only fixture for manifest validation, never used for inference.
        weights.write_bytes(b"test")
        name = "uma-s-1p2p1"
        native.write_bytes(b"NETUMA02" + b"".join(
            len(x).to_bytes(4, "little") + x.encode("ascii") for x in (name, SOURCE, sha(weights))))
        provenance = dict(kind=kind, checkpoint_sha256=sha(weights))
        if refs:
            provenance["reference_tables"] = {p.name: sha(p) for p in refs}
        Path(str(native) + ".json").write_text(json.dumps(dict(
            model={"model": name}, format="NETUMA02", tasks=["omol"], source=SOURCE,
            sha256=sha(native), provenance=provenance)))

    def test_freeze_pairs_the_same_checkpoint_across_systems(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)
            weights = model / "fixture.pt"
            self.write_pair(weights, model / "model.numa")
            out = model / "output"
            prepare(INPUTS, model, out)
            for case in CASES:
                cfg = load(out / (case + ".json"))["settings"]
                self.assertEqual(cfg["fs"], 0.1)
                self.assertFalse(cfg["real_weights"])
                self.assertNotIn("atom_refs", cfg)
                self.assertNotIn("form_refs", cfg)
                self.assertEqual(cfg["checkpoint"]["sha256"], sha(weights))
                self.assertEqual(cfg["positions"]["sha256"], sha(INPUTS / case / "positions.npy"))
                self.assertEqual(cfg["mm_xml"]["sha256"], sha(INPUTS / case / "system.xml"))
                self.assertEqual((cfg["warmup"], cfg["steps"], cfg["repeats"]), (100, 1000, 5))
                self.assertEqual((cfg["case"], cfg["target"]), (case, "representative"))
                self.assertFalse(cfg["actual_baseline"] or cfg["mlLongRange"])
                self.assertEqual(len(cfg["ml_atoms"]), 27)
            weights.write_bytes(b"mismatch")
            with self.assertRaisesRegex(ValueError, "weights"):
                prepare(INPUTS, model, model / "bad")
            self.assertFalse((model / "bad" / "ligand.json").exists())

    def test_cli_accepts_model_relative_and_absolute_paths_with_tables(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root).resolve()
            out = model / "cases"
            weights, native = model / "custom.pt", model / "custom.numa"
            atom, form = model / "atom.yaml", model / "form.yaml"
            # Cached tables can have a user-visible filename and a distinct blob name.
            blob = model / "cached-content"
            blob.write_text("omol: {}\n")
            atom.symlink_to(blob)
            form.write_text("refs: {}\n")
            self.write_pair(weights, native, kind="checkpoint", refs=(atom, form))
            result = subprocess.run(
                [sys.executable, "-m", "benchmarks.prepare_solvated", "--inputs", INPUTS,
                 "--model-dir", model, "--out", out, "--checkpoint", weights.name,
                 "--converted", native, "--atom-refs", atom, "--form-refs", form.name, "--fs", "1.0"],
                text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for case in CASES:
                cfg = load(out / f"{case}.json")["settings"]
                for key, path in (("checkpoint", weights), ("converted", native),
                                  ("atom_refs", atom), ("form_refs", form)):
                    self.assertEqual(cfg[key], dict(path=str(path.resolve()), sha256=sha(path)))
                self.assertEqual((cfg["fs"], cfg["target"]), (1.0, "representative"))
                integrator = integrator_for(cfg, "openmm")
                self.assertEqual(integrator.getStepSize().value_in_unit(unit.femtosecond), 1.0)
                self.assertTrue(cfg["real_weights"])
                self.assertFalse(cfg["actual_baseline"])
            atom.write_text("changed")
            with self.assertRaisesRegex(ValueError, "File changed"):
                load(out / "complex.json")

    def test_missing_or_changed_table_rejects_both_cases(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)
            table = model / "atom.yaml"
            table.write_text("omol: {}\n")
            self.write_pair(model / "fixture.pt", model / "model.numa", refs=(table,))
            out = model / "cases"
            with self.assertRaisesRegex(ValueError, "Reference tables differ"):
                prepare(INPUTS, model, out)
            table.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Reference tables differ"):
                prepare(INPUTS, model, out, atom_refs=table.name)
            self.assertFalse(out.exists())

    def test_invalid_timestep_rejected_before_reading_inputs(self):
        for fs in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(fs=fs), self.assertRaises(ValueError):
                prepare("missing", "missing", "unused", fs=fs)

    def test_table_hash_cannot_hide_a_second_table_with_the_same_name(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)
            atom, form = model / "atom/table.yaml", model / "form/table.yaml"
            atom.parent.mkdir()
            form.parent.mkdir()
            atom.write_text("omol: {}\n")
            form.write_text("refs: {}\n")
            self.write_pair(model / "fixture.pt", model / "model.numa", refs=(form,))
            out = model / "cases"
            with self.assertRaisesRegex(ValueError, "distinct filenames"):
                prepare(INPUTS, model, out, atom_refs=atom, form_refs=form)
            self.assertFalse(out.exists())

    def test_swapped_table_roles_are_rejected_when_recorded(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)
            atom, form = model / "atom.yaml", model / "form.yaml"
            atom.write_text("omol: {}\n")
            form.write_text("refs: {}\n")
            self.write_pair(model / "fixture.pt", model / "model.numa", refs=(atom, form))
            sidecar = model / "model.numa.json"
            meta = json.loads(sidecar.read_text())
            meta["provenance"]["reference_roles"] = {"atom_refs": atom.name, "form_refs": form.name}
            sidecar.write_text(json.dumps(meta))
            out = model / "cases"
            with self.assertRaisesRegex(ValueError, "roles"):
                prepare(INPUTS, model, out, atom_refs=form, form_refs=atom)
            self.assertFalse(out.exists())
            prepare(INPUTS, model, out, atom_refs=atom, form_refs=form)
            self.assertEqual(load(out / "ligand.json")["settings"]["atom_refs"]["sha256"], sha(atom))

    def test_second_case_failure_does_not_write_first(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)
            self.write_pair(model / "fixture.pt", model / "model.numa")
            shutil.copytree(INPUTS / "ligand", model / "ligand")
            out = model / "cases"
            with self.assertRaises(FileNotFoundError):
                prepare(model, model, out)
            self.assertFalse(out.exists())
