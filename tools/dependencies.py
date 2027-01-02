"""Audit build dependencies from files and distribution metadata, without loading any platform."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def versions(mode):
    lock = ROOT / ("tools/uma/requirements-cpu.txt" if mode == "reference" else "requirements-cpu.txt")
    pinned = {}
    for line in lock.read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        if " @ " in line:
            pinned["openmmml"] = "1.9"
        else:
            name, value = line.split("==")
            pinned[name] = value
    if mode == "offline":
        pinned = {k: pinned[k] for k in ("cmake", "swig", "ninja", "scikit-build-core", "openmm")}
        pinned["openmm-cuda-13"] = "8.6.1"
    return pinned, hashlib.sha256(lock.read_bytes()).hexdigest()


def check(mode):
    pinned, lock = versions(mode)
    report = {}
    for package, expected in pinned.items():
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = None
        report[package] = dict(expected=expected, installed=version, passed=version == expected)
    valid = sys.version_info[:2] == (3, 12) and all(d["passed"] for d in report.values())
    if valid and mode == "reference":
        from tools.uma.checkpoint import verify_reference_source

        verify_reference_source()
    return dict(mode=mode, python=sys.version, lock_sha256=lock, packages=report, passed=valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cpu", "offline", "reference"])
    result = check(parser.parse_args().mode)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 1)
