"""The protocol is testable on Python 3.9 with no accelerators or libraries."""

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
                for name in ("approval.py", "bindings.py", "libOpenMMUma.so", "libOpenMMUmaCUDA.so"):
                    archive.writestr("openmm_uma/" + name, name)
            record = manifest(wheel)
            verify(record, record["files"])
            with self.assertRaisesRegex(ValueError, "Installed native"):
                verify(record, {})
            with self.assertRaisesRegex(ValueError, "Rebuild"):
                verify(dict(record, sources={}), record["files"])

    def test_mutated_checkpoint(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            weights = base / "fixture.pt"
            weights.write_bytes(b"test")
            native = base / "dimer.numa"
            native.write_bytes(b"native")
            (base / "dimer.numa.json").write_text(
                json.dumps(
                    dict(
                        model={"model": "uma-s-1p2p1"},
                        system={},
                        source=SOURCE,
                        sha256=sha(native),
                        provenance={"kind": "synthetic", "checkpoint_sha256": sha(weights)},
                    )
                )
            )
            config = json.loads(Path("benchmarks/water.json").read_text())
            file = base / "frozen.json"
            file.write_text(json.dumps(freeze(config, base)))
            self.assertFalse(load(file)["settings"]["real_weights"])
            meta = Path(str(native) + ".json")
            meta.write_text(json.dumps(dict(json.loads(meta.read_text()), source="unrelated")))
            with self.assertRaisesRegex(ValueError, "source"):
                freeze(config, base)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "File changed"):
                load(file)
