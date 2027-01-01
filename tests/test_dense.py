"""Exercise the same pre-capture routing policy as the plugin, without CUDA."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


class DensePlanTests(unittest.TestCase):
    def test_bias_choice_warmup_and_error_handling(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dense_plan"
            subprocess.run(["c++", "-std=c++17", "-Isrc/cuda", "tests/native/dense_plan.cpp",
                            "-o", str(path)], check=True)
            subprocess.run([str(path)], check=True)
