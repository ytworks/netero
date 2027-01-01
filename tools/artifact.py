"""Tie native wheel payloads to the reviewed source without importing their code."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def sources(root=ROOT):
    inputs = [
        root / p for p in ("CMakeLists.txt", "pyproject.toml", "tools/offline.sh", "tools/toolkit.py",
                           "tools/resources.py")
    ]
    inputs.extend((root / "python/openmm_uma").glob("*.py"))
    inputs.extend(p for p in (root / "src").rglob("*") if p.is_file())
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in sorted(inputs)}


def manifest(wheel):
    with ZipFile(wheel) as archive:
        files = {
            name: sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
            if name.startswith("openmm_uma/") and name.endswith((".so", ".py"))
        }
    if not {
        "openmm_uma/libOpenMMUma.so",
        "openmm_uma/libOpenMMUmaCUDA.so",
        "openmm_uma/__init__.py",
        "openmm_uma/api.py",
        "openmm_uma/bindings.py",
    } <= set(files):
        raise ValueError("Missing CUDA plugin, Python API or bindings")
    if "openmm_uma/approval.py" in files:
        raise ValueError("The development GPU gate must stay outside the runtime wheel")
    return dict(
        wheel=wheel.name,
        wheel_sha256=sha256(wheel.read_bytes()).hexdigest(),
        files=files,
        sources=sources(),
    )


def verify(record, installed):
    if record["sources"] != sources():
        raise ValueError("Rebuild the native wheel from the reviewed checkout")
    payload = {k: v for k, v in installed.items() if k.startswith("openmm_uma/")}
    if not payload or payload != record["files"]:
        raise ValueError("Installed native files differ from the offline wheel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(manifest(args.wheel), indent=2, sort_keys=True) + "\n")
