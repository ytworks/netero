"""Measure the independent FP32 and FP64 FAIR-Chem CPU reference spread."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import metrics


def assess(fp32, repeat, fp64, limits):
    metadata = [json.loads(str(ref["metadata"])) for ref in (fp32, repeat, fp64)]
    seeds = [meta.pop("seed") for meta in metadata]
    modes = [meta.pop("mode") for meta in metadata]
    if not (metadata[0] == metadata[1] == metadata[2] and seeds[0] == seeds[2] != seeds[1]
            and modes == ["single_point", "single_point", "single_point_fp64"]):
        raise ValueError("expected matching system, weights and software with distinct FP32 seeds")
    report = dict(checkpoint_sha256=metadata[0]["checkpoint_sha256"], seeds=seeds[:2])
    passed = True
    for name, a, b in (("fp32_vs_fp64", fp32, fp64), ("repeat_vs_fp64", repeat, fp64),
                       ("fp32_vs_repeat", fp32, repeat)):
        report[name], ok = metrics(a, b, limits)
        passed &= ok
    report["passed"] = passed
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp32", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("fp64", type=Path)
    parser.add_argument("--limits", type=Path, default=Path("acceptance.json"))
    args = parser.parse_args()
    with (np.load(args.fp32, allow_pickle=False) as fp32,
          np.load(args.repeat, allow_pickle=False) as repeat,
          np.load(args.fp64, allow_pickle=False) as fp64):
        result = assess(fp32, repeat, fp64, json.loads(args.limits.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
