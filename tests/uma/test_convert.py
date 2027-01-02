"""Parameter accounting, model format and acceptance checks without PyTorch."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.uma.checkpoint import cpu_torch, synthetic_config, synthetic_tasks
from tools.uma import convert
from tools.uma.compare import check_edges, metrics
from tools.uma.convert import check_config, task_parameters, verify
from tools.uma.fixture import fixture, RandomWeights
from tools.uma.lower import MEDIUM, SHAPES, SMALL, TASKS, System, Weights, digest, tensor_layout
from tools.uma.repeatability import assess


class TestConversion(unittest.TestCase):
    def test_reference_tables_cannot_overwrite_each_other_before_loading_weights(self):
        from tools.uma import reference

        with tempfile.TemporaryDirectory() as root:
            ckpt = Path(root, "test.pt")
            ckpt.write_bytes(b"unused")
            atom, form = [Path(root, d, "table.yaml") for d in ("atom", "form")]
            for table in (atom, form):
                table.parent.mkdir()
                table.write_text(table.parent.name)
            args = dict(atom_refs=atom, form_refs=form)
            with patch.object(convert, "cpu_torch", side_effect=AssertionError("loaded weights")):
                with self.assertRaisesRegex(ValueError, "distinct filenames"):
                    convert.convert(ckpt, digest(ckpt), SMALL, Path(root, "model.numa"), **args)
            with patch.object(reference, "cpu_torch", side_effect=AssertionError("loaded weights")):
                with self.assertRaisesRegex(ValueError, "distinct filenames"):
                    reference.capture(ckpt, digest(ckpt), {}, Path(root, "ref.npz"), **args)

    def test_dimer_matches_noncontiguous_ml_selection_in_example(self):
        frame = json.loads(Path("tests/uma/dimer.json").read_text())
        records = [line.split() for line in Path("examples/water.pdb").read_text().splitlines()
                   if line.startswith("HETATM") and line.split()[5] in ("1", "3")]
        self.assertEqual(frame["z"], [{"O": 8, "H": 1}[r[-1]] for r in records])
        self.assertEqual(frame["positions"], [list(map(float, r[6:9])) for r in records])

    def test_repeatability_requires_distinct_seeds_and_identical_weights(self):
        limits = json.loads(Path("acceptance.json").read_text())

        def ref(seed, mode="single_point", checkpoint="same", energy=0.):
            return dict(metadata=json.dumps(dict(checkpoint_sha256=checkpoint, seed=seed, mode=mode)),
                        energy=energy, forces=np.zeros((1, 3)))

        fp64 = ref(41, "single_point_fp64")
        self.assertTrue(assess(ref(41), ref(43), fp64, limits)["passed"])
        self.assertFalse(assess(ref(41), ref(43, energy=1.), fp64, limits)["passed"])
        for repeat in (ref(41), ref(43, checkpoint="other")):
            with self.assertRaisesRegex(ValueError, "matching"):
                assess(ref(41), repeat, fp64, limits)

    def test_cpu_wheel_check_precedes_torch_import(self):
        for wheel in ("2.13.0+cu130", "2.12.0+cpu"):
            with patch("tools.uma.checkpoint.version", return_value=wheel):
                with self.assertRaisesRegex(RuntimeError, "CPU"):
                    cpu_torch()

    def test_source_check_precedes_any_fairchem_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp, "fairchem/core")
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("raise AssertionError('untrusted source executed')")
            with patch("sys.path", [tmp]), patch("tools.uma.checkpoint.version", return_value="2.13.0+cpu"):
                with self.assertRaisesRegex(RuntimeError, "FAIR-Chem"):
                    cpu_torch()

    def test_reject_unknown_architecture_and_head(self):
        for model in (SMALL, MEDIUM):
            shape = SHAPES[model]
            config = synthetic_config(shape)
            check_config(config, shape)
            for key, value in (("num_experts", 2), ("direct_forces", True), ("mmax", 1),
                               ("unknown_weight", 1), ("use_quaternion_wigner", False)):
                with self.subTest(model=model, field=key), self.assertRaises(ValueError):
                    check_config(dict(config, backbone=dict(config["backbone"], **{key: value})), shape)
            with self.assertRaisesRegex(ValueError, "heads"):
                check_config(dict(config, heads={}), shape)

    def test_must_reject_missing_extra_or_malformed_weights(self):
        for x in (np.zeros((4, 3), "f4"), np.zeros((3, 4), "f2"), np.full((3, 4), np.nan, "f4")):
            with self.assertRaises(ValueError):
                Weights({"matrix": x}).take("matrix", 3, 4)
        with self.assertRaises(KeyError):
            Weights({}).take("missing", 1)
        with self.assertRaisesRegex(ValueError, "unhandled"):
            Weights({"extra": np.ones(2, "f4")}).check()

    def test_task_references_and_force_scale(self):
        tasks = synthetic_tasks(SMALL)
        constants = task_parameters(tasks, SMALL)
        self.assertEqual(list(constants), list(TASKS[SMALL]))
        for params in constants.values():
            self.assertAlmostEqual(params["rmsd"], 1.342)
            self.assertEqual(params["element_refs"][8], .8)
        next(t for t in tasks if t["name"] == "omol_forces")["normalizer"]["rmsd"] = 2.
        with self.assertRaisesRegex(ValueError, "coordinate derivative"):
            task_parameters(tasks, SMALL)

    def test_incompatible_task_outputs_are_rejected(self):
        for field, value in (("level", "system"), ("out_spec", {"dim": [3], "dtype": "float16"}),
                             ("out_spec", {"dim": [1], "dtype": "float32"})):
            tasks = synthetic_tasks(MEDIUM)
            next(t for t in tasks if t["name"] == "omol_forces")[field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "output"):
                task_parameters(tasks, MEDIUM)

    def test_ema_wrapping_matches_fairchem_single_and_distributed_models(self):
        names = {"backbone.norm.affine_bias": 1, "output_heads.energyandforcehead.head.energy_block.0.bias": 2}
        for prefix in ("", "module.", "module.module."):
            state = {prefix + name: value for name, value in names.items()}
            self.assertEqual(convert.canonical_ema(state), (prefix, names))
        for invalid in (dict(names, **{"module.backbone.norm.affine_bias": 4}),
                        {"module.module.module.backbone.sphere_embedding.weight": 1}, {}):
            with self.assertRaisesRegex(ValueError, "EMA"):
                convert.canonical_ema(invalid)

    def test_legacy_medium_config_has_dataset_list_and_unordered_head(self):
        config = synthetic_config(SHAPES[MEDIUM])
        backbone = config["backbone"]
        backbone.pop("dataset_mapping")
        backbone.update(model_version="1.1", dataset_list=["oc20", "omol", "omat", "odac", "omc"],
                        use_global_embedding=False, moe_dropout=0.05, use_pbc=True, use_pbc_single=True)
        config["heads"]["energyandforcehead"]["dataset_names"] = ["omol", "omat", "oc20", "omc", "odac"]
        check_config(config, SHAPES[MEDIUM])
        backbone["dataset_list"].append("omol")
        with self.assertRaisesRegex(ValueError, "dataset"):
            check_config(config, SHAPES[MEDIUM])

    def test_legacy_medium_uses_its_own_five_tasks(self):
        for t in ("oc22", "oc25"):
            system = System((8, 1, 1), t, 0, 0)
            system.validate(SMALL)
            with self.assertRaisesRegex(ValueError, "does not support"):
                system.validate(MEDIUM)

    def test_audit_training_options_without_accepting_unknown_model_changes(self):
        shape = SHAPES[SMALL]
        config = synthetic_config(shape)
        config.update(logger={"token": "secret-example"}, _recursive_=True, _convert_="all")
        config["backbone"].update(optimizer="adam", regress_stress=False)
        config["heads"]["energyandforcehead"]["head_kwargs"].update(reduce="sum", prefix=None)
        audit = check_config(config, shape)
        self.assertEqual(audit["ignored_options"], ["backbone.optimizer", "model._convert_",
                                                     "model._recursive_", "model.logger"])
        self.assertNotIn("secret-example", json.dumps(audit))
        config["heads"]["energyandforcehead"]["head_kwargs"]["reduce"] = "mean"
        with self.assertRaisesRegex(ValueError, "head_kwargs"):
            check_config(config, shape)

    def test_auxiliary_stress_head_requires_proven_module_and_all_its_tensors(self):
        config = synthetic_config(SHAPES[MEDIUM])
        config["heads"]["stress"] = dict(module=convert.STRESS_MODULE)
        names = check_config(config, SHAPES[MEDIUM])["auxiliary_stress_heads"]
        self.assertEqual(names, ["stress"])
        data = RandomWeights(35)
        convert.account_auxiliary(data, names, 8)
        self.assertEqual(len(data.records), 8)
        self.assertEqual(data.records["output_heads.stress.l2_linear.weight"]["shape"], (3, 1, 8))
        self.assertTrue(all(x["role"] == "stress_only" for x in data.records.values()))
        with self.assertRaisesRegex(KeyError, "scalar_block"):
            convert.account_auxiliary(Weights({}), names, 8)
        config["heads"]["stress"]["module"] = "unknown.StressHead"
        with self.assertRaisesRegex(ValueError, "auxiliary"):
            check_config(config, SHAPES[MEDIUM])

    def test_all_tasks_are_required_even_when_only_one_is_used(self):
        tasks = synthetic_tasks(SMALL)
        with self.assertRaisesRegex(ValueError, "energy or forces for oc22"):
            task_parameters([t for t in tasks if t["name"] != "oc22_energy"], SMALL)

    def test_reproducible_auditable_and_unmerged(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fixture.numa"
            for model in (SMALL, MEDIUM):
                data = fixture(out, model, tiny=True)
                self.assertNotIn("system", data)
                self.assertNotIn("routing", data)
                self.assertEqual(data["sha256"], digest(out))
                self.assertEqual(data["sha256"], fixture(out, model, tiny=True)["sha256"])
                self.assertEqual(len(data["outputs"]), 3 + SHAPES[model].layers)
                self.assertEqual(out.read_bytes()[:8], b"NETUMA02")
                self.assertEqual(data["tasks"], list(TASKS[model]))
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    verify(out, "0"*64)
                name = "backbone.blocks.0.edge_wise.so2_conv_1.so2_m_conv.0.fc.weights"
                record = data["parameters"][name]
                expected_shape = (4, 16*SHAPES[model].degree, 16*SHAPES[model].degree)
                self.assertEqual(record["shape"], expected_shape)
                values = np.fromfile(out, dtype="<f4", count=np.prod(expected_shape),
                                     offset=record["offset_bytes"]).reshape(expected_shape)
                np.testing.assert_array_equal(values, RandomWeights(41).read(name, expected_shape))

    def test_full_width_tensor_footprint_uses_file_sizes_above_four_gib(self):
        for model in (SMALL, MEDIUM):
            records = list(tensor_layout(SHAPES[model]))
            self.assertEqual(len(dict(records)), len(records))
            raw = sum(4*int(np.prod(extent)) for _, extent in records)
            self.assertGreater(raw, (1 << 32) if model == MEDIUM else 100000000)

    def test_missing_or_repeated_periodic_image_is_detected(self):
        ref = {"edge_index": [[0, 0], [0, 0]], "edge_vec": [[-3, 0, 0], [3, 0, 0]]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edges.tsv"
            path.write_text("0 0 3 0 0\n0 0 -3 0 0\n")
            check_edges(path.parent, ref)
            path.write_text("0 0 3 0 0\n0 0 3 0 0\n")
            with self.assertRaisesRegex(ValueError, "unmatched"):
                check_edges(path.parent, ref)

    def test_absolute_and_per_atom_limits_apply_concurrently(self):
        limits = json.loads(Path("acceptance.json").read_text())
        ref = {"energy": 0., "forces": [0., 0., 0.]}
        self.assertTrue(metrics(ref, ref, limits)[1])
        self.assertFalse(metrics(dict(ref, energy=0.9*limits["energy_abs_ev"]), ref, limits)[1])
        self.assertFalse(metrics(dict(ref, forces=[0, np.nan, 0]), ref, limits)[1])
