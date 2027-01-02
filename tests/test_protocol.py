"""The protocol is testable on Python 3.9 with no accelerators or libraries."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmarks.manifest import freeze, load, sha
from benchmarks.report import summarize, write
from benchmarks.runner import simulation, trial, counter_delta
from tools.uma import SOURCE


def trials():
    return [
        dict(
            case=label,
            round=i,
            ms_step=ms,
            elapsed_ns=ms * 10**9,
            model="uma-m-1p1",
            weights="same",
            conditions="frozen",
            gpu_uuid="device",
            fs=2,
            steps=1000,
            warmup=100,
            precision="mixed",
            target="production",
            passed=True,
            math_mode="fp32",
            chunk_size=4096,
            edge_checkpointing=None if label == "A" else "recompute_per_chunk",
            gemm_plan=None if label == "A" else "backend=cublaslt;math=fp32;ozaki_plans=0;batched_plans=0",
            geometry_policy=None if label == "A" else "bounded_frame_cache",
            geometry_cache_mib=None if label == "A" else 256,
            geometry_cache_bytes=None if label == "A" else 0,
            geometry_cached_chunks=None if label == "A" else 0,
            geometry_builds=None if label == "A" else 22,
            geometry_reuses=None if label == "A" else 0,
            fallback_plans=None if label == "A" else 0,
            separate_bias_plans=None if label == "A" else 0,
            backend="single_point" if label == "A" else "cublaslt",
            mixed=True,
            ml_group=2,
            mm_reference="A",
            mm_energy_relative=0,
            mm_force_relative=0,
            total_energy_relative=0,
            total_force_relative=0,
            total_energy_abs_ev=0,
            total_energy_per_atom_ev=0,
            total_force_rmse_ev_A=0,
            total_force_max_ev_A=0,
            split_energy_relative=0,
            split_force_relative=0,
            equivalent=True,
            real_weights=True,
            actual_baseline=True,
            peak_mib=40,
            force_max_ev_A=1e-7,
            energy_abs_ev=1e-7,
            energy_per_atom_ev=1e-8,
            force_rmse_ev_A=1e-8,
            revision="revision",
            mm_evaluations=80,
        )
        for i in range(5)
        for label, ms in zip("ABCD", (100, 4, 2, 1))
    ]


class ProtocolTests(unittest.TestCase):
    def test_plan_totals_survive_steady_measurement_and_aggregation(self):
        rows = trials()
        for row in rows:
            if row["case"] != "A":
                row.update(fallback_plans=3, separate_bias_plans=4,
                           steady_counters=dict(fallbacks=0, host_syncs=2))
        rows[-1]["fallback_plans"] = 5
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            timings = write(folder)["timings"]
            self.assertEqual(timings["B"]["max_fallbacks"], 3)
            self.assertEqual(timings["D"]["max_fallbacks"], 5)
            self.assertEqual(timings["C"]["max_separate_bias_plans"], 4)
            self.assertEqual(timings["B"]["max_host_syncs"], 2)
            self.assertIsNone(timings["A"]["max_fallbacks"])
            self.assertEqual(json.loads((folder / "summary.json").read_text())["timings"], timings)
            with (folder / "summary.csv").open() as f:
                cases = {row["case"]: row for row in csv.DictReader(f)}
            self.assertEqual(cases["D"]["max_fallbacks"], "5")
            self.assertEqual(cases["D"]["max_separate_bias_plans"], "4")
            self.assertIn("代替計画数", (folder / "report.md").read_text())

    def test_geometry_and_edge_checkpointing_are_separate(self):
        from benchmarks.runner import checkpoint_policy

        for mode, policy in (("0", "bounded_frame_cache"), ("1", "recompute_per_layer")):
            settings = checkpoint_policy(False, mode)
            self.assertEqual(settings, dict(geometry_policy=policy, geometry_cache_mib=256))
            rows = [dict(row, **settings) if row["case"] != "A" else row for row in trials()]
            stats = summarize(rows)["timings"]
            for key in settings:
                self.assertEqual(stats["C"][key], settings[key])
                self.assertIsNone(stats["A"][key])
                self.assertIsNone(checkpoint_policy(True, mode)[key])
        # Single-chunk activation/batched-radial modes are valid under bounded_frame_cache
        # and rejected when recompute_per_layer is forced.
        for ec in ("single_chunk_activation_cache", "single_chunk_batched_radial_cache"):
            rows = [dict(row, edge_checkpointing=ec) if row["case"] != "A" else row for row in trials()]
            self.assertEqual(summarize(rows)["timings"]["B"]["edge_checkpointing"], ec)
            rows_bad = [dict(row, geometry_policy="recompute_per_layer") if row["case"] != "A" else row for row in rows]
            with self.assertRaisesRegex(ValueError, "Geometry reuse"):
                summarize(rows_bad)
        with self.assertRaisesRegex(ValueError, "NETERO_RECOMPUTE"):
            checkpoint_policy(False, "auto")
        for budget in (0, 128, 2**31-1):
            self.assertEqual(checkpoint_policy(False, "0", budget)["geometry_cache_mib"], budget)
        for budget in (-1, 2**31, 0.5, True):
            with self.assertRaisesRegex(ValueError, "geometry"):
                checkpoint_policy(False, "0", budget)

    def test_last_native_evaluation_supplies_actual_geometry_and_plan_counts(self):
        from benchmarks.runner import native_snapshot
        from unittest.mock import Mock

        force, ctx = Mock(), object()
        for method, value in dict(getGeometryCacheBytes=125000, getGeometryCachedChunks=2,
                                  getGeometryBuildCount=24, getGeometryReuseCount=42,
                                  getFallbackCount=1, getSeparateBiasCount=3,
                                  getEdgeCount=10000,
                                  getEdgeCheckpointing="single_chunk_batched_radial_cache",
                                  getGemmPlanSummary="backend=cublaslt;math=fp32;ozaki_plans=0;batched_plans=4",
                                  getGraphCaptures=2, getGraphReplays=12,
                                  getGraphRecaptures=0).items():
            getattr(force, method).return_value = value
        row = native_snapshot(force, ctx)
        self.assertEqual(row["fallback_plans"], 1)
        self.assertEqual(row["separate_bias_plans"], 3)
        self.assertEqual(row["geometry_reuses"], 42)
        self.assertEqual(row["edges"], 10000)
        self.assertEqual(row["edge_checkpointing"], "single_chunk_batched_radial_cache")
        self.assertEqual(row["gemm_plan"], "backend=cublaslt;math=fp32;ozaki_plans=0;batched_plans=4")
        self.assertIsNone(native_snapshot(None, ctx)["fallback_plans"])
        self.assertIsNone(native_snapshot(None, ctx)["edge_checkpointing"])
        self.assertIsNone(native_snapshot(None, ctx)["gemm_plan"])
        rows = trials()
        for r in rows:
            if r["case"] != "A":
                r["edge_checkpointing"] = row["edge_checkpointing"]
                r["gemm_plan"] = row["gemm_plan"]
        rows[2].update(**row)
        c = summarize(rows)["timings"]["C"]
        self.assertEqual(c["max_geometry_cache_bytes"], 125000)
        self.assertEqual(c["max_geometry_cached_chunks"], 2)
        self.assertEqual(c["max_geometry_builds"], 24)
        self.assertEqual(c["max_geometry_reuses"], 42)
        self.assertEqual(c["edge_checkpointing"], "single_chunk_batched_radial_cache")
        self.assertEqual(c["gemm_plan"], "backend=cublaslt;math=fp32;ozaki_plans=0;batched_plans=4")
        force.getEdgeCount.side_effect = RuntimeError("invalid device state")
        with self.assertRaisesRegex(RuntimeError, "invalid device state"):
            native_snapshot(force, ctx)

    def test_missing_or_invalid_native_plan_counts_are_rejected(self):
        for name in ("fallback_plans", "separate_bias_plans", "geometry_cache_bytes",
                     "geometry_cached_chunks", "geometry_builds", "geometry_reuses"):
            rows = trials()
            for invalid in (None, -1, True):
                rows[1][name] = invalid
                with self.assertRaisesRegex(ValueError, name):
                    summarize(rows)
            del rows[1][name]
            with self.assertRaisesRegex(ValueError, name):
                summarize(rows)

    def test_timing_rejects_forced_separate_bias_before_hardware(self):
        from unittest.mock import patch
        from benchmarks.runner import check_timing_options

        with patch.dict(os.environ, {"NETERO_SEPARATE_BIAS": "1"}):
            with self.assertRaisesRegex(ValueError, "NETERO_SEPARATE_BIAS"):
                check_timing_options()
        with patch.dict(os.environ, {"NETERO_OZAKI_FORCE": "1"}):
            with self.assertRaisesRegex(ValueError, "NETERO_OZAKI_FORCE"):
                check_timing_options()
        with patch.dict(os.environ, {"NETERO_OZAKI": "0"}):
            with self.assertRaisesRegex(ValueError, "NETERO_OZAKI"):
                check_timing_options()

    def test_pme_helper_can_be_imported_before_ml_registry_discovery(self):
        code = """
import sys
sys.path.insert(0, 'python')
from openmm_uma.ml import fix_link_pme
assert 'openmmml' not in sys.modules and 'openmm' not in sys.modules
"""
        with TemporaryDirectory() as temp:
            subprocess.run([sys.executable, "-S", "-c", code], check=True,
                           env={"PATH": os.environ["PATH"], "OPENMM_PLUGIN_DIR": temp})

    def test_uma_accuracy_is_independent_of_the_speed_goal(self):
        rows = trials()
        for row in rows:
            if row["case"] == "D":
                row.update(ms_step=1.1, elapsed_ns=1100000000)
        result = summarize(rows)
        self.assertTrue(result["accuracy_passed"])
        self.assertFalse(result["achieved_100x"])
        self.assertGreater(result["remaining_factor"], 1)

    def test_tf32_measurement_is_ineligible_even_when_errors_are_small(self):
        for mode in ("tf32", "ozaki"):
            with self.subTest(mode=mode):
                rows = [dict(r, math_mode=mode, passed=False) if r["case"] != "A" else r for r in trials()]
                result = summarize(rows)
                self.assertFalse(result["qualified"])
                self.assertFalse(result["achieved_100x"])
                self.assertEqual(result["math_mode"], mode)
                self.assertIsNone(result["accuracy_passed"])
                # Large deviations are reported without granting qualification.
                rows[-1]["energy_abs_ev"] = 0.04
                self.assertEqual(summarize(rows)["timings"]["D"]["energy_abs_ev"], 0.04)
                rows[-1]["math_mode"] = "fp32"
                with self.assertRaises(ValueError):
                    summarize(rows)

    def test_missing_or_inaccurate_mm_data_cannot_pass(self):
        for name in ("mm_force_relative", "mm_energy_relative", "total_energy_relative",
                     "total_force_relative", "split_energy_relative", "split_force_relative"):
            rows = trials()
            rows[-1][name] = 0.05
            with self.assertRaises(ValueError):
                summarize(rows)
            del rows[-1][name]
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_b_total_must_match_a_in_absolute_units_even_if_stock_is_s(self):
        from benchmarks.accuracy import compare, validate_errors
        from benchmarks.report import LIMITS

        zero = [(0., 0., 0.)] * 3
        forces = [(1e5, 0., 0.), (0., 0., 0.), (1e8, 0., 0.)]
        ref = dict(ml_particles=[0], ml_support=[0], physical=[0, 1], ml_group=4,
                   ml_energy=0., mm_energy=1e6, total_energy=1e6, ml_forces=zero,
                   mm_forces=forces, total_forces=forces)
        shifted = [forces[0], (0.3, 0., 0.), (0., 0., 0.)]
        candidate = dict(ref, mm_energy=1e6 + .03, total_energy=1e6 + .03,
                         mm_forces=shifted, total_forces=shifted)
        # Absolute errors compare to A, even when the stock relative errors vanish.
        errors = compare(candidate, ref, candidate)
        self.assertEqual(errors["total_force_relative"], 0.)
        self.assertEqual(errors["total_energy_relative"], 0.)
        self.assertGreater(errors["total_energy_abs_ev"], LIMITS["energy_abs_ev"])
        self.assertEqual(errors["total_energy_per_atom_ev"], errors["total_energy_abs_ev"] / 2)
        self.assertGreater(errors["total_force_max_ev_A"], LIMITS["force_max_ev_A"])
        self.assertAlmostEqual(errors["total_force_rmse_ev_A"],
                               errors["total_force_max_ev_A"] / 6**0.5)
        settings = dict(mixed=True, math_mode="fp32", **errors)
        with self.assertRaisesRegex(ValueError, "total_energy_abs_ev"):
            validate_errors(dict(case="B", **settings), LIMITS)
        for case in ("C", "D"):
            self.assertTrue(validate_errors(dict(case=case, **settings), LIMITS))
        for field in ("total_energy_abs_ev", "total_energy_per_atom_ev",
                      "total_force_max_ev_A", "total_force_rmse_ev_A"):
            rows = trials()
            rows[1][field] = 1.
            with self.assertRaisesRegex(ValueError, field):
                summarize(rows)
            del rows[1][field]
            with self.assertRaisesRegex(ValueError, field):
                summarize(rows)

    def test_stock_control_required_when_baseline_already_uses_cupotential(self):
        rows = [dict(r, mm_reference="S") for r in trials()]
        self.assertFalse(summarize(rows)["qualified"])
        rows.extend([dict(r, case="S", mm_evaluations=0) for r in rows if r["case"] == "A"])
        self.assertTrue(summarize(rows)["qualified"])
        rows[0]["mm_evaluations"] = 0
        with self.assertRaisesRegex(ValueError, "cuPotential"):
            summarize(rows)

    def test_fully_ml_system_has_no_mm_screen(self):
        rows = [dict(r, mixed=False, ml_group=-1) for r in trials() if r["case"] in ("A", "B")]
        from benchmarks.accuracy import MM_METRICS

        for row in rows:
            for metric in MM_METRICS:
                del row[metric]
        self.assertTrue(summarize(rows)["qualified"])
        rows[2]["force_max_ev_A"] = 1
        with self.assertRaisesRegex(ValueError, "force_max"):
            summarize(rows)

    def test_free_group_excludes_pme_subtraction_and_reciprocal_space(self):
        from benchmarks.accuracy import choose_group

        class Force:
            def __init__(self, direct, reciprocal=-1):
                self.direct = direct
                self.reciprocal = reciprocal

            def getForceGroup(self):
                return self.direct

            def getReciprocalSpaceForceGroup(self):
                return self.reciprocal

        self.assertEqual(choose_group([Force(1, 2), Force(31)]), 3)
        with self.assertRaisesRegex(ValueError, "force group"):
            choose_group([Force(i) for i in range(1, 32)])

    def test_link_force_projection_and_solvent_do_not_hide_ml_errors(self):
        from benchmarks.accuracy import compare, physical_support
        from benchmarks.report import LIMITS

        class Site:
            def getNumParticles(self):
                return 2

            def getParticle(self, i):
                return [0, 1][i]

        class System:
            def isVirtualSite(self, i):
                return i == 2

            def getVirtualSite(self, i):
                return Site()

        self.assertEqual(physical_support(System(), [0, 2]), [0, 1])
        zeros = [(0., 0., 0.)] * 1000
        ref = dict(ml_particles=[0, 2], ml_support=[0, 1], physical=[0, 1, *range(3, 1000)],
                   ml_group=4, ml_energy=2., mm_energy=0., total_energy=2.,
                   ml_forces=zeros, mm_forces=zeros, total_forces=zeros)
        # 0.1 kJ/mol/nm on a link parent is below the maximum threshold,
        # but would incorrectly pass the RMSE test if diluted by the solvent.
        wrong = zeros[:]
        wrong[1] = (0.1, 0., 0.)
        errors = compare(dict(ref, ml_forces=wrong, total_forces=wrong), ref, ref)
        self.assertGreater(errors["force_rmse_ev_A"], LIMITS["force_rmse_ev_A"])
        self.assertLess(errors["force_max_ev_A"], LIMITS["force_max_ev_A"])
        errors = compare(dict(ref, mm_energy=8e-5, total_energy=2.00008), ref, ref)
        self.assertEqual(errors["energy_abs_ev"], 0.)
        self.assertEqual(errors["mm_energy_relative"], 8e-5)
        self.assertLess(errors["total_energy_relative"], LIMITS["total_energy_relative"])
        self.assertAlmostEqual(errors["split_energy_relative"], 0.)

    def test_refusal_before_any_probes(self):
        # Register the audit hook before importing the GPU launcher. Refuse
        # process execution or loading any compute stack, including torch.
        code = """
import runpy, sys
def hook(event, args):
    if event=="subprocess.Popen" or (event=="import" and
       args[0].split(".")[0] in {"torch","openmm","cupy","pynvml","cuda","numpy"}):
        raise AssertionError(str(args[:1]))
    if event=="ctypes.dlopen" and args[0]:
        raise AssertionError("unexpected library")
sys.addaudithook(hook)
module=sys.argv.pop(1)
runpy.run_module(module,run_name="__main__")
"""
        for mod, args in (
            ("benchmarks.validation", ["test"]),
            ("benchmarks.runner", []),
            ("benchmarks.runner", ["--profile", "ncu"]),
        ):
            result = subprocess.run(
                [sys.executable, "-c", code, mod, *args],
                capture_output=True,
                text=True,
                env={"PATH": os.environ["PATH"]},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("GPU disabled pending", result.stderr)

    def test_reject_indirect_launch_before_imports(self):
        from unittest.mock import patch

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GPU disabled pending"):
                simulation({}, "A", None)
            with self.assertRaisesRegex(RuntimeError, "GPU disabled pending"):
                trial({}, "A", None, {})

    def test_require_counters_inside_the_timing_window(self):
        before = {"evaluations": 80, "captures": 1, "replays": 79}
        after = {"evaluations": 1080, "captures": 1, "replays": 1079}
        self.assertEqual(counter_delta(before, after, True, True)["evaluations"], 1000)
        for key, value in (("evaluations", 80), ("captures", 2), ("replays", 79)):
            with self.assertRaises(ValueError):
                counter_delta(before, dict(after, **{key: value}), True, True)

    def test_ratios_use_paired_conditions_and_wall_time(self):
        stats = summarize(trials())
        self.assertEqual(stats["ratios"], {"A/B": 25, "A/C": 50, "A/D": 100, "B/C": 2, "C/D": 2})
        self.assertTrue(stats["achieved_100x"])
        self.assertEqual(stats["timings"]["D"]["ns_day"], 172.8)

    def test_short_synthetic_or_inequivalent_not_eligible(self):
        for flag, value in (
            ("target", "representative"),
            ("real_weights", False),
            ("actual_baseline", False),
            ("steps", 500),
        ):
            rows = [dict(r, **{flag: value}) for r in trials()]
            for row in rows:
                row["elapsed_ns"] = row["ms_step"] * row["steps"] * 1e6
            self.assertFalse(summarize(rows)["achieved_100x"])
        data = [dict(r, equivalent=r["case"] != "D") for r in trials()]
        stats = summarize(data)
        self.assertEqual(stats["fastest"], "C")
        self.assertFalse(stats["achieved_100x"])
        self.assertEqual(stats["reduction_us"], 1000)

    def test_reject_invalid_comparisons(self):
        for key, value in (
            ("gpu_uuid", "another"),
            ("weights", "other"),
            ("ms_step", 0),
            ("mm_evaluations", 0),
            ("passed", False),
            ("fs", 4),
            ("backend", "other"),
            ("geometry_policy", "recompute_per_layer"),
            ("geometry_cache_mib", 128),
            ("edge_checkpointing", "store"),
            ("edge_checkpointing", "single_chunk_batched_radial_cache"),
            ("gemm_plan", "backend=cublaslt;math=fp32;ozaki_plans=1;batched_plans=0"),
            ("gemm_plan", ""),
            ("elapsed_ns", 1),
        ):
            data = trials()
            data[-1][key] = value
            with self.assertRaises(ValueError):
                summarize(data)

    def test_missing_validation_records_are_ineligible(self):
        for key in ("mm_evaluations", "force_max_ev_A"):
            with self.assertRaises(ValueError):
                summarize(
                    [dict(row, **{key: (0 if key == "mm_evaluations" else 0.5)}) for row in trials()]
                )
        incomplete = trials()[:-1]
        self.assertFalse(summarize(incomplete)["qualified"])

    def test_legacy_timings_are_separate(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            old = path / "old.json"
            old.write_text(json.dumps(dict(openmm="8.5", ms_step=200, checkpoint_sha256="same")))
            cfg = {"legacy_result": {"path": str(old), "sha256": sha(old)}}
            (path / "manifest.json").write_text(json.dumps({"settings": cfg}))
            (path / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in trials()))
            result = write(path)
            self.assertFalse(result["qualified"])
            self.assertEqual(result["ratios"]["A/B"], 25)
            self.assertIn("8.5", (path / "report.md").read_text())

    def test_report_outputs(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            (path / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in trials()))
            write(path)
            self.assertEqual(len((path / "summary.csv").read_text().splitlines()), 5)
            self.assertIn("A/D", (path / "report.md").read_text())

    def test_require_the_reviewed_native_build(self):
        from tools.artifact import manifest, verify
        from zipfile import ZipFile

        with TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "synthetic.whl"
            with ZipFile(wheel, "w") as archive:
                for name in ("__init__.py", "api.py", "bindings.py", "libOpenMMUma.so", "libOpenMMUmaCUDA.so"):
                    archive.writestr("openmm_uma/" + name, name)
            record = manifest(wheel)
            verify(record, record["files"])
            with self.assertRaisesRegex(ValueError, "Installed native"):
                verify(record, {})
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                verify(dict(record, sources={}), record["files"])

    def test_mutated_checkpoint(self):
        from benchmarks.prepare import prepare

        with TemporaryDirectory() as d:
            base = Path(d)
            weights = base / "fixture.pt"
            weights.write_bytes(b"test")
            native = base / "model.numa"
            header = b"NETUMA02" + b"".join(
                len(x).to_bytes(4, "little") + x.encode("ascii")
                for x in ("uma-s-1p2p1", SOURCE, sha(weights))
            )
            native.write_bytes(header)
            (base / "model.numa.json").write_text(
                json.dumps(
                    dict(
                        model={"model": "uma-s-1p2p1"},
                        format="NETUMA02", tasks=["omol"],
                        source=SOURCE,
                        sha256=sha(native),
                        provenance={"kind": "synthetic", "checkpoint_sha256": sha(weights)},
                    )
                )
            )
            config = json.loads(Path("benchmarks/water.json").read_text())
            for prefix in (b"NETUMA01", header[:-1] + b"!"):
                native.write_bytes(prefix)
                with self.assertRaisesRegex(ValueError, "NETUMA02"):
                    freeze(config, base)
            native.write_bytes(header)
            prepare(base)
            for case in ("mixed", "dimer", "monomer", "octamer"):
                config_case = load(base / (case + ".json"))["settings"]
                self.assertEqual(config_case["converted"]["sha256"], sha(native))
                self.assertNotIn("system", config_case)
            with self.assertRaisesRegex(ValueError, "task"):
                freeze(dict(config, task="unknown"), base)
            with self.assertRaisesRegex(ValueError, "spin"):
                freeze(dict(config, spin=1.5), base)
            changed = freeze(dict(config, charge=1), base)
            self.assertEqual(changed["settings"]["charge"], 1)
            self.assertEqual(changed["settings"]["converted"]["sha256"], sha(native))
            file = base / "frozen.json"
            file.write_text(json.dumps(freeze(config, base)))
            self.assertFalse(load(file)["settings"]["real_weights"])
            meta = Path(str(native) + ".json")
            meta.write_text(json.dumps(dict(json.loads(meta.read_text()), source="unrelated")))
            with self.assertRaisesRegex(ValueError, "File changed"):
                load(file)
            with self.assertRaisesRegex(ValueError, "source"):
                freeze(config, base)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "File changed"):
                load(file)
