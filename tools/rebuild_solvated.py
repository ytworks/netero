"""Rebuild the optional 5YJ8 input bundle from two hash-pinned wwPDB files."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .solvated import cell, forcefield, make_mm, verified

SOURCES = {
    "5YJ8.pdb": ("https://files.rcsb.org/download/5YJ8.pdb",
                 "acc62a08941c57026ad96bf59484dfdb2acb64402a10c7dc70b69af9c9e34c48"),
    "8W9.cif": ("https://files.rcsb.org/ligands/download/8W9.cif",
                "ad5f31feb533f952d8bf1d85d332f580a0059581b6582f0ef0c65b0535fc7627"),
}
SEED = 41


def compact_template(xml, names):
    # Replace repeated SMILES prefixes and the generator's internal atom
    # labels. Leave all force constants and indices unchanged.
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    res = root.find("Residues/Residue")
    prefix = res.attrib["name"]
    atoms = res.findall("Atom")
    labels = {a.attrib["name"]: name for a, name in zip(atoms, names, strict=True)}
    for item in root.iter():
        for key, value in item.attrib.items():
            if key in ("atomName1", "atomName2") or (key == "name" and item in atoms):
                item.set(key, labels[value])
            elif value.startswith(prefix):
                item.set(key, "8W9"+value[len(prefix):])
    return ET.tostring(root, encoding="unicode") + "\n"


def ligand_template(pdb, cif, dest):
    """Use the bound pose, CCD connectivity and hydrogen names, including the neutral amine."""
    from openff.toolkit import Molecule
    from openff.toolkit.utils import AmberToolsToolkitWrapper
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    from rdkit import Chem
    import openmm as mm
    from openmm import app, unit

    pose = {s[12:16].strip(): tuple(float(s[i:i+8]) for i in (30, 38, 46))
            for s in pdb if s.startswith("HETATM") and s[17:26] == "8W9 A 701"}
    # These rows refer only to the exact CCD revision verified in main().
    rows = [s.split() for s in cif.splitlines() if s.startswith("8W9 ")][:55]
    if len(rows) != 55 or set(pose) != {r[1] for r in rows[:14]}:
        raise ValueError("Unexpected pose or CCD atom list")
    graph = Chem.RWMol()
    ids = {r[1]: graph.AddAtom(Chem.Atom(r[3])) for r in rows[:14]}
    hydrogens = defaultdict(list)
    for _, a, b, order, *_ in rows[27:]:
        if b.startswith("H"):
            hydrogens[ids[a]].append(b)
        else:
            graph.AddBond(ids[a], ids[b], {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE}[order])
    Chem.SanitizeMol(graph)
    conf = Chem.Conformer(len(ids))
    for name, i in ids.items():
        conf.SetAtomPosition(i, pose[name])
    graph.AddConformer(conf)
    mol = Chem.AddHs(graph, addCoords=True)
    names = list(ids) + [hydrogens[h.GetNeighbors()[0].GetIdx()].pop(0)
                        for h in mol.GetAtoms() if h.GetAtomicNum() == 1]
    if names != [r[1] for r in rows[:27]] or mol.GetNumBonds() != 28 or Chem.GetFormalCharge(mol):
        raise ValueError("8W9 does not match the CCD")
    ligand = Molecule.from_rdkit(mol, hydrogens_are_explicit=True)
    ligand.name = "8W9"
    for atom, name in zip(ligand.atoms, names, strict=True):
        atom.name = name
    ligand.assign_partial_charges("am1bcc", use_conformers=ligand.conformers,
                                  toolkit_registry=AmberToolsToolkitWrapper())
    generator = SMIRNOFFTemplateGenerator(molecules=[ligand], forcefield="openff-2.2.1")
    xml = generator.generate_residue_template(ligand)
    (dest / "8w9.xml").write_text(compact_template(xml, names))
    top = app.Topology()
    residue = top.addResidue("8W9", top.addChain("L"), "701")
    atoms = [top.addAtom(name, app.Element.getByAtomicNumber(a.GetAtomicNum()), residue)
             for name, a in zip(names, mol.GetAtoms(), strict=True)]
    for b in mol.GetBonds():
        top.addBond(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()])
    xyz = [mm.Vec3(*v) for v in mol.GetConformer().GetPositions()] * unit.angstrom
    return app.Modeller(top, xyz)


def solvate(case, solute, dest, platform):
    import numpy as np
    import openmm as mm
    from openmm import app, unit

    def diameter(x):
        return max(float(np.linalg.norm(x[i:] - p, axis=1).max()) for i, p in enumerate(x))

    model = app.Modeller(solute.topology, solute.positions)
    n = model.topology.getNumAtoms()
    initial = np.array(model.positions.value_in_unit(unit.nanometer))
    width = max(2.0, math.ceil((diameter(initial) + 1.05)*100)/100)
    vectors = tuple(mm.Vec3(*v) for v in cell(case, width)) * unit.nanometer
    model.addSolvent(forcefield(dest), model="tip3p", boxVectors=vectors, neutralize=True)
    system = make_mm(model.topology, dest)
    ctx = mm.Context(system, mm.VerletIntegrator(0.0001), platform)
    ctx.setPositions(model.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 40)
    positions = ctx.getState(getPositions=True).getPositions(asNumpy=True)
    extent = diameter(positions.value_in_unit(unit.nanometer)[:n])
    if width - extent < 1.0:
        raise ValueError(f"Insufficient periodic separation after minimization: {width-extent}")
    pdb = io.StringIO()
    app.PDBFile.writeFile(model.topology, positions, pdb)
    body = "".join(s for s in pdb.getvalue().splitlines(True) if not s.startswith("REMARK"))
    xyz = io.StringIO()
    np.savetxt(xyz, positions.value_in_unit(unit.angstrom), fmt="%.17g")
    for ext, content in (("pdb", body), ("xyz", xyz.getvalue())):
        (dest / f"{case}.{ext}.gz").write_bytes(gzip.compress(content.encode("ascii"), mtime=0))
    counts = Counter(r.name for r in model.topology.residues())
    return dict(atoms=system.getNumParticles(), solute_atoms=n, protein_residues=60 if case == "complex" else 0,
                waters=counts["HOH"], ions={r: counts[r] for r in ("NA", "CL") if counts[r]},
                width_nm=width, solute_diameter_nm=extent, minimum_image_gap_lower_bound_nm=width-extent)


def build(src, dest):
    pdb, cif = [verified(src / key, digest).decode("ascii") for key, (_, digest) in SOURCES.items()]
    import openmm as mm
    from openmm import app

    platform = mm.Platform.getPlatformByName("Reference")
    dest.mkdir(parents=True, exist_ok=False)
    random.seed(SEED)
    lines = pdb.splitlines()
    ligand = ligand_template(lines, cif, dest)
    protein = [s[:16]+" "+s[17:] for s in lines
               if s.startswith("ATOM  ") and s[21] == "A" and s[16] in " A"]
    structure = app.PDBFile(io.StringIO("\n".join(protein)+"\nEND\n"))
    complex_ = app.Modeller(structure.topology, structure.positions)
    variants = complex_.addHydrogens(forcefield(dest), pH=7.0, platform=platform)
    complex_.add(ligand.topology, ligand.positions)
    cases = {}
    for name, model in (("ligand", ligand), ("complex", complex_)):
        cases[name] = solvate(name, model, dest, platform)
        print(name, cases[name])
    doc = dict(sources={k: dict(url=url, sha256=digest) for k, (url, digest) in SOURCES.items()},
               chain="A", altloc="A", ligand="8W9 A 701", protein_variants=variants, protein_pH=7.0,
               mm=["ff14SB", "TIP3P", "OpenFF Sage 2.2.1", "AM1-BCC"], seed=SEED,
               minimization_iterations_max=40, position_unit="angstrom", cases=cases,
               sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(dest.iterdir())})
    (dest / "sources.json").write_text(json.dumps(doc, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as empty:
        os.environ["OPENMM_PLUGIN_DIR"] = empty
        build(args.src, args.out)
