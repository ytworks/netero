"""Check both example launchers without importing OpenMM."""
from contextlib import redirect_stderr
import io
import os
import sys
import unittest
from unittest.mock import patch

from examples import simulation, solvated

LAUNCHERS = ((simulation, ["test.numa"]), (solvated, ["--checkpoint", "test.numa", "--case", "ligand"]))


class ExampleFlags(unittest.TestCase):
    def invoke(self, example, required, *flags):
        with patch.object(sys, "argv", [example.__file__, *required, *flags]), \
                patch.dict(os.environ, {}, clear=True), \
                patch.dict(sys.modules, {"openmm": None, "openmm_uma": None, "numpy": None}), \
                patch.object(example, "run") as run:
            example.main()
            return run.call_args.args[0]

    def test_unchanged_defaults_and_maximum_cache(self):
        for example, required in LAUNCHERS:
            with self.subTest(example=example.__name__):
                args = self.invoke(example, required)
                self.assertEqual((args.platform, args.math_mode, args.geometry_cache_mib, args.fs),
                                 ("Reference", "fp32", 256, 0.1))
                args = self.invoke(example, required, "--geometry-cache-mib", "2147483647")
                self.assertEqual(args.geometry_cache_mib, 2**31 - 1)

    def test_invalid_options_fail_before_import_or_gpu_gate(self):
        invalid = [("--fs", v) for v in ("nan", "inf", "-1", "0")]
        invalid += [("--geometry-cache-mib", v) for v in ("-1", "2147483648", "1.5")]
        invalid += [("--math-mode", "tf32"), ("--math-mode", "tf32", "--platform", "CUDA",
                                              "--backend", "cutlass"),
                    ("--math-mode", "ozaki"), ("--math-mode", "ozaki", "--platform", "CUDA",
                                               "--backend", "cutlass")]
        for example, required in LAUNCHERS:
            for flags in invalid:
                with self.subTest(example=example.__name__, flags=flags), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        self.invoke(example, required, *flags)
                    self.assertEqual(error.exception.code, 2)

    def test_valid_tf32_still_requires_approval_before_import(self):
        for example, required in LAUNCHERS:
            with self.subTest(example=example.__name__), self.assertRaisesRegex(RuntimeError, "GPU disabled"):
                self.invoke(example, required, "--math-mode", "tf32", "--platform", "CUDA",
                            "--backend", "cublaslt", "--fs", "1.0", "--geometry-cache-mib", "0")
