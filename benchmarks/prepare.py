"""Prepare representative benchmark cases from one audited CPU checkpoint."""

import argparse
import itertools
import json
from pathlib import Path

from .manifest import freeze, sha

ROOT = Path(__file__).resolve().parents[1]


def geometries():
    """Single water, nonperiodic dimer, periodic dimer-in-water, and an octamer."""
    common = json.loads((ROOT / "benchmarks/water.json").read_text())
    yield "mixed", common
    full = dict(common, ml_atoms=[])
    yield "dimer", full
    for name, side in (("monomer", 1), ("octamer", 2)):
        yield name, dict(full, structure=name + ".pdb", converted=name + ".numa")


def pdb(side):
    xyz = json.loads((ROOT / "tests/uma/water.json").read_text())["positions"]
    lines = []
    for mol, cell in enumerate(itertools.product(range(side), repeat=3), 1):
        for i, name in enumerate(("O", "H1", "H2")):
            x, y, z = (a + 3.15 * b for a, b in zip(xyz[i], cell))
            lines.append(
                f"HETATM{(mol - 1) * 3 + i + 1:5} {name:<4} HOH A{mol:4}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2}"
            )
    return "\n".join(lines + ["END", ""])


def prepare(folder):
    from tools.uma.convert import convert
    from tools.uma.lower import System

    dimer = json.loads((folder / "dimer.numa.json").read_text())
    pinned = dimer["provenance"]["checkpoint_sha256"]
    checkpoint = folder / "fixture.pt"
    if sha(checkpoint) != pinned:
        raise ValueError("Use the same checkpoint for all representative systems")
    for name, config in geometries():
        if "structure" in config:
            side = {"monomer": 1, "octamer": 2}[name]
            (folder / config["structure"]).write_text(pdb(side))
            system = System((8, 1, 1) * (side**3), "omol", 0, 1)
            convert(checkpoint, pinned, dimer["model"]["model"], system, folder / config["converted"])
        record = freeze(config, folder)
        (folder / (name + ".json")).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="output of tests/uma/dimer.sh")
    prepare(parser.parse_args().folder)
