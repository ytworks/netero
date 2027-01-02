"""Materialize two frozen, explicitly solvated systems without ligand setup tools."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1] / "examples" / "data" / "5yj8"
CASES = ("ligand", "complex")
CUTOFF = 0.9  # nm


def verified(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected input hash for {path}")
    return data


def cell(case, width):
    """OpenMM reduced cell vectors, in nm. CRYST1 alone rounds the tilt."""
    if case == "ligand":
        last = (0, 0, width)
    elif case == "complex":
        last = (width/2, width/2, width/math.sqrt(2))
    else:
        raise ValueError("Unknown case")
    if not math.isfinite(width) or min(width, last[2]) <= 2*CUTOFF:
        raise ValueError("Cell too small for PME cutoff")
    return ((width, 0, 0), (0, width, 0), last)


def forcefield(root):
    from openmm import app

    return app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml", str(root / "8w9.xml"))


def make_mm(topology, root):
    import openmm as mm
    from openmm import app, unit

    system = forcefield(root).createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=CUTOFF * unit.nanometer,
        constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    nb, = (f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    nb.setExceptionsUsePeriodicBoundaryConditions(True)
    return system


def materialize(out, root=ROOT):
    doc = json.loads((root / "sources.json").read_text())
    checked = {key: verified(root / key, doc["sha256"][key])
               for key in ("8w9.xml", *(c + ext for c in CASES for ext in (".pdb.gz", ".xyz.gz")))}
    import io
    import numpy as np
    import openmm as mm
    from openmm import app, unit

    if mm.Platform.getOpenMMVersion() != "8.6.1":
        raise RuntimeError("Solvated inputs require OpenMM 8.6.1")
    for case in CASES:
        spec = doc["cases"][case]
        pdb = gzip.decompress(checked[case+".pdb.gz"])
        top = app.PDBFile(io.StringIO(pdb.decode("ascii"))).topology
        xyz = np.loadtxt(io.BytesIO(gzip.decompress(checked[case+".xyz.gz"])))
        if not (xyz.shape == (top.getNumAtoms(), 3) == (spec["atoms"], 3) and np.isfinite(xyz).all()):
            raise ValueError("Invalid input coordinate array")
        vectors = cell(case, spec["width_nm"])
        top.setPeriodicBoxVectors(tuple(mm.Vec3(*row) for row in vectors) * unit.nanometer)
        mm_system = make_mm(top, root)
        indices = [a.index for a in top.atoms() if a.residue.name == "8W9"]
        if len(indices) != 27:
            raise ValueError("Expected one complete neutral 8W9")
        dest = out / case
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "topology.pdb").write_bytes(pdb)
        (dest / "system.xml").write_text(mm.XmlSerializer.serialize(mm_system))
        np.save(dest / "positions.npy", xyz, allow_pickle=False)
        hashes = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest()
                  for f in ("topology.pdb", "positions.npy", "system.xml")}
        metadata = dict(spec, case=case, ml_atoms=indices, sha256=hashes,
                        position_unit="angstrom", box_nm=vectors,
                        sources_sha256=hashlib.sha256((root / "sources.json").read_bytes()).hexdigest())
        (dest / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
        print(f"{case} atoms={xyz.shape[0]} ml_atoms={len(indices)} width_nm={spec['width_nm']} -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/solvated"))
    args = parser.parse_args()
    with TemporaryDirectory() as empty:
        os.environ["OPENMM_PLUGIN_DIR"] = empty
        materialize(args.out)
