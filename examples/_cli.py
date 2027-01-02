"""Shared options for the water and solvated examples. Keep imports CPU-safe."""
import argparse
import math
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


def positive_fs(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("Expected a finite positive timestep in fs")
    fs = float(value)
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("Expected a finite positive timestep in fs")
    return fs


def settings(args):
    label = "fp32" if args.math_mode == "fp32" else f"{args.math_mode} (advisory only)"
    return f"{label} chunk={args.chunk_size} geometry_cache_mib={args.geometry_cache_mib} fs={args.fs}"


def launch(parser, run, *, default_fs=0.1):
    parser.add_argument("--platform", choices=["Reference", "CUDA"], default="Reference")
    parser.add_argument("--integrator", choices=["openmm", "cupotential"], default="openmm")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--fs", type=positive_fs, default=default_fs, help="Positive timestep in femtoseconds")
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--backend", choices=["custom", "cublaslt", "cutlass"], default="cublaslt")
    parser.add_argument("--chunk-size", type=int, choices=[512, 1024, 2048, 4096], default=4096)
    parser.add_argument("--math-mode", choices=["fp32", "tf32", "ozaki"], default="fp32",
                        help="TF32 and Ozaki are for separate CUDA cuBLASLt experiments only")
    parser.add_argument("--geometry-cache-mib", type=int, default=256,
                        help="Additional geometry storage per Force and Context in MiB")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("Use a positive step count")
    if not 0 <= args.geometry_cache_mib < 2**31:
        parser.error("--geometry-cache-mib must be an integer from 0 through 2147483647")
    if args.math_mode != "fp32" and (args.backend != "cublaslt" or args.platform != "CUDA"):
        parser.error(f"{args.math_mode.upper()} requires --platform CUDA --backend cublaslt")
    if args.platform == "Reference":
        if "cupotential" in (getattr(args, "mode", None), getattr(args, "mm_backend", None), args.integrator):
            parser.error("cuPotential requires --platform CUDA")
        # Reference is built in. Prevent auto-loading any platform plugin.
        with TemporaryDirectory() as empty:
            previous = os.environ.get("OPENMM_PLUGIN_DIR")
            os.environ["OPENMM_PLUGIN_DIR"] = empty
            try:
                run(args)
            finally:
                if previous is None:
                    del os.environ["OPENMM_PLUGIN_DIR"]
                else:
                    os.environ["OPENMM_PLUGIN_DIR"] = previous
        return

    gate = Path(__file__).resolve().parents[1] / "tools/approval.py"
    runpy.run_path(str(gate))["require_gpu"]()
    from openmm_uma import load_cuda_plugin

    load_cuda_plugin()
    run(args)
