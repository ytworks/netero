"""The Reference timing protocol and its rejection paths need no compute imports."""

import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks import solvated_cpu as cpu


def settings():
    return dict(case="ligand", target="representative", actual_baseline=False, model="uma-s-1p2p1",
                structure={"sha256": "pdb"}, positions={"sha256": "positions"},
                mm_xml={"sha256": "xml"}, checkpoint={"sha256": "original"},
                converted={"sha256": "native"}, ml_atoms=list(range(27)),
                task="omol", charge=0, spin=1, mlLongRange=False, mm_backend="openmm",
                inference="single_point", seed=41, fs=0.1, real_weights=False,
                source="fairchem", report_every=0, warmup=100, steps=1000, repeats=5)


class SolvatedCPUTests(unittest.TestCase):
    def test_example_refuses_cuda_before_loading_openmm_or_inputs(self):
        from examples.solvated import main

        argv = ["solvated.py", "--case", "complex", "--platform", "CUDA",
                "--checkpoint", "missing.numa", "--mm-backend", "cupotential"]
        with patch.dict("os.environ", {}, clear=True), patch.object(sys, "argv", argv), \
                patch.dict(sys.modules, {"openmm": None, "openmm_uma": None}):
            with self.assertRaisesRegex(RuntimeError, "GPU disabled pending"):
                main()

    def test_import_is_compute_free(self):
        # A standalone import must leave plugin isolation and cpu_torch() possible.
        subprocess.run([sys.executable, "-S", "-c", """
import sys
def guard(event, args):
    if event == "import" and args[0].split(".")[0] in (
            "torch", "openmm", "numpy", "fairchem", "pynvml", "cuda"):
        raise AssertionError(args[0])
sys.addaudithook(guard)
import benchmarks.solvated_cpu
"""], check=True)

    def test_unsupported_configs_stop_before_starting_workers(self):
        cfg = settings()
        cpu.check_settings(cfg)
        for key, value in dict(case="water", mm_backend="cupotential", integrator_backend="cupotential",
                               target="production", actual_baseline=True, seed=37,
                               structure=None, positions=None, mm_xml=None, charge=1,
                               ml_atoms=[3]*27, fs=0, spin=2, mlLongRange=True, links_nm=[[0, 1, .1]],
                               removeConstraints=False, task="omat", inference="turbo",
                               report_every=1).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                cpu.check_settings(dict(cfg, **{key: value}))

    def test_indirect_integrator_request_cannot_bypass_gpu_gate(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GPU disabled pending"):
                cpu.integrator_for({}, "cupotential")

    def test_timing_uses_three_consecutive_windows_on_one_trajectory(self):
        sim = Mock()
        # 7 s warmup, then 6 / 3 / 9 ms per step.
        with patch.object(cpu.time, "perf_counter_ns",
                          side_effect=[0, 7_000_000_000, 0, 18_000_000, 0, 9_000_000, 0, 27_000_000]):
            result = cpu.measure(sim, 0.1)
        self.assertEqual([call.args for call in sim.step.call_args_list], [(2,), (3,), (3,), (3,)])
        self.assertEqual(result["samples_ns"], [18_000_000, 9_000_000, 27_000_000])
        self.assertEqual(result["warmup_s"], 7)
        self.assertEqual(result["ms_step"], 6)
        self.assertEqual((result["min_ms"], result["max_ms"]), (3, 9))
        self.assertAlmostEqual(result["std_ms"], 6**.5)
        self.assertAlmostEqual(result["ns_day"], 1.44)

    def test_one_fs_changes_ns_day_without_scaling_the_observed_time(self):
        ticks = [0, 1, 0, 18_000_000, 0, 9_000_000, 0, 27_000_000]
        with patch.object(cpu.time, "perf_counter_ns", side_effect=ticks):
            result = cpu.measure(Mock(), 1.0)
        self.assertEqual(result["ms_step"], 6)
        self.assertAlmostEqual(result["ns_day"], 14.4)

    def test_result_distinguishes_reference_from_production(self):
        record = dict(settings=settings(), conditions="digest")
        rows = {case: dict(ms_step=ms, samples_ns=[ms*3_000_000]*3,
                           atoms=123, initial_sha256="same", constraints=22, errors={})
                for case, ms in (("A", 4), ("B", 8))}
        with TemporaryDirectory() as temp:
            out = Path(temp)
            cpu.write_result(out, record, rows)
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(result["platform"], "Reference")
            self.assertEqual(result["case"], "ligand")
            self.assertEqual(result["hashes"]["mm_xml"], "xml")
            self.assertEqual(result["ratios"]["A/B"], .5)
            self.assertFalse(result["actual_baseline"])
            self.assertEqual(result["steps"], 3)
            self.assertEqual(record["settings"]["steps"], 1000)
            with (out / "samples.csv").open() as stream:
                samples = list(csv.DictReader(stream))
            self.assertEqual([float(s["ms_step"]) for s in samples], [4]*3+[8]*3)
            with (out / "result.csv").open() as stream:
                self.assertEqual([r["case"] for r in csv.DictReader(stream)], ["A", "B"])
            mismatched = dict(rows, B=dict(rows["B"], initial_sha256="other"))
            with self.assertRaisesRegex(ValueError, "initial"):
                cpu.write_result(out, record, mismatched)
