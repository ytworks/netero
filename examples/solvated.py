"""Run 8W9 in explicit water with or without the 5YJ8 Tudor domain."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

CASES = ("ligand", "complex")
FILES = dict(structure="topology.pdb", mm_xml="system.xml", positions="positions.npy")
ML_GROUP = 1
EMBEDDING = dict(task="omol", charge=0, spin=1, mlLongRange=False, removeConstraints=True)
DYNAMICS = dict(temperature_K=300, friction_ps=1, fs=0.1, constraint_tolerance=1e-5, seed=41)


def _check_ligand(topology, system, ml):
    import openmm as mm

    residues = list(topology.residues())
    ligand = [r for r in residues if r.name == "8W9"]
    if len(ligand) != 1:
        raise ValueError("Expected one 8W9 residue")
    atoms = list(ligand[0].atoms())
    if (ml != [a.index for a in atoms] or any(type(i) is not int for i in ml)
            or Counter(a.element.symbol for a in atoms) != dict(C=10, H=13, N=3, O=1)):
        raise ValueError("Expected the 27 atoms of neutral 8W9 in topology order")
    selected = set(ml)

    def pairs(bonds):
        result = set()
        for a, b in bonds:
            if (a in selected) != (b in selected):
                raise ValueError("Covalent bond or constraint crosses the ML/MM boundary")
            if a in selected:
                result.add(tuple(sorted((a, b))))
        return result

    # Constrained H bonds may be absent from the harmonic bond force.
    pdb = pairs((a.index, b.index) for a, b in topology.bonds())
    xml = pairs(system.getConstraintParameters(i)[:2] for i in range(system.getNumConstraints()))
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            xml.update(pairs(force.getBondParameters(i)[:2] for i in range(force.getNumBonds())))
    if len(pdb) != 28 or pdb != xml:
        raise ValueError("8W9 bonds missing or different in the topology and MM system")


def _check_solvent(case, topology, system, ml):
    import openmm as mm
    from openmm import unit

    protein = water = 0
    for residue in topology.residues():
        if residue.name == "8W9":
            continue
        atoms = list(residue.atoms())
        if residue.name == "HOH" and sorted(a.element.symbol for a in atoms) == ["H", "H", "O"]:
            water += 1
        elif {"N", "CA", "C", "O"} <= {a.name for a in atoms}:
            protein += 1
        elif len(atoms) != 1 or atoms[0].element.symbol not in ("Na", "Cl"):
            raise ValueError("Unexpected MM residue " + residue.name)
    if not water or protein != (60 if case == "complex" else 0):
        raise ValueError("Wrong protein or water content for this case")

    forces = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if (len(forces) != 1 or forces[0].getNonbondedMethod() != mm.NonbondedForce.PME
            or forces[0].getNumParticles() != system.getNumParticles()
            or not forces[0].getExceptionsUsePeriodicBoundaryConditions()
            or not math.isclose(forces[0].getEwaldErrorTolerance(), 5e-4)
            or not math.isclose(forces[0].getCutoffDistance().value_in_unit(unit.nanometer), 0.9)):
        raise ValueError("Expected PME with periodic exceptions, tolerance 5e-4 and 0.9 nm cutoff")
    nb = forces[0]
    charges = [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
               for i in range(system.getNumParticles())]
    if not (abs(math.fsum(charges)) < 1e-4 and abs(math.fsum(charges[i] for i in ml)) < 1e-4):
        raise ValueError("Expected a neutral 8W9 ligand and neutralized cell")


def _restore_cell(case, topology, system, metadata):
    import numpy as np
    from openmm import unit

    box = system.getDefaultPeriodicBoxVectors()
    vectors = tuple(v.value_in_unit(unit.nanometer) for v in box)
    xyz = np.array(vectors)
    shape = np.eye(3) if case == "ligand" else np.array(
        [[1, 0, 0], [0, 1, 0], [0.5, 0.5, math.sqrt(0.5)]])
    pdb_box = topology.getPeriodicBoxVectors()
    if (pdb_box is None or not np.all(np.diag(xyz) > 1.8)
            or not np.allclose(xyz, metadata["width_nm"] * shape, atol=1e-12, rtol=0)
            or not np.allclose(xyz, metadata["box_nm"], atol=1e-12, rtol=0)):
        raise ValueError("Invalid periodic cell in MM system or metadata")

    # PDB rounds CRYST1 lengths. At exactly 60 degrees, OpenMM may reduce
    # either tilt +a/2 to the equivalent -a/2 after reading the angles.
    rounded = np.array(pdb_box.value_in_unit(unit.nanometer))
    if case == "complex":
        rounded[2, :2] = np.abs(rounded[2, :2])
    if not np.allclose(xyz, rounded, atol=1e-4, rtol=0):
        raise ValueError("PDB and MM periodic cells differ")
    topology.setPeriodicBoxVectors(vectors * unit.nanometer)


def load_case(inputs, case):
    """Load verified inputs without any tools used to generate the force field."""
    if case not in CASES:
        raise ValueError("Unknown solvated case")
    folder = Path(inputs) / case
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["case"] != case:
        raise ValueError("Metadata case mismatch")
    for filename in FILES.values():
        expected = meta["sha256"].get(filename)
        if not expected or hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Input hash mismatch for " + filename)

    import numpy as np
    import openmm as mm
    from openmm import app, unit

    pdb = app.PDBFile(str(folder / FILES["structure"]))
    system = mm.XmlSerializer.deserialize((folder / FILES["mm_xml"]).read_text())
    xyz = np.load(folder / FILES["positions"], allow_pickle=False)
    if not meta["atoms"] == system.getNumParticles() == pdb.topology.getNumAtoms():
        raise ValueError("Atom counts differ")
    if (meta["position_unit"] != "angstrom" or xyz.shape != (meta["atoms"], 3)
            or xyz.dtype != np.float64 or not np.isfinite(xyz).all()
            or not np.allclose(xyz, pdb.positions.value_in_unit(unit.angstrom), atol=0.00051, rtol=0)):
        raise ValueError("Expected full precision positions in angstroms matching topology.pdb")
    ml = meta["ml_atoms"]
    _check_ligand(pdb.topology, system, ml)
    _check_solvent(case, pdb.topology, system, ml)
    _restore_cell(case, pdb.topology, system, meta)
    return pdb.topology, system, xyz * unit.angstrom, ml


def make_system(checkpoint, *, inputs, case, mm_backend="openmm", graph=True, backend="cublaslt",
                chunk_size=4096):
    from openmm_uma import MLPotential

    topology, mm, positions, ml = load_case(inputs, case)
    potential = MLPotential("uma", checkpoint=checkpoint)
    system = potential.createMixedSystem(
        topology, mm, ml, **EMBEDDING, forceGroup=ML_GROUP, mm_backend=mm_backend,
        graph=graph, backend=backend, chunk_size=chunk_size)
    return topology, system, positions


def run(args):
    import openmm as mm
    from openmm import app, unit
    from openmm_uma import create_integrator

    topology, system, positions = make_system(
        args.checkpoint, inputs=args.inputs, case=args.case, mm_backend=args.mm_backend,
        graph=args.graph, backend=args.backend, chunk_size=args.chunk_size)
    temperature = DYNAMICS["temperature_K"] * unit.kelvin
    integrator = create_integrator(
        temperature, DYNAMICS["friction_ps"] / unit.picosecond, DYNAMICS["fs"] * unit.femtosecond,
        backend=args.integrator, seed=DYNAMICS["seed"], constraint_tolerance=DYNAMICS["constraint_tolerance"])
    properties = {"DeviceIndex": "0", "Precision": "mixed"} if args.platform == "CUDA" else {}
    simulation = app.Simulation(topology, system, integrator,
                                mm.Platform.getPlatformByName(args.platform), properties)
    simulation.context.setPositions(positions)
    simulation.context.setVelocitiesToTemperature(temperature, DYNAMICS["seed"])
    simulation.step(args.steps)
    energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
    if not math.isfinite(energy.value_in_unit(unit.kilojoules_per_mole)):
        raise RuntimeError("Nonfinite potential energy")
    print(f"{args.case} {args.platform} fp32 mm={args.mm_backend} integrator={args.integrator} "
          f"atoms={system.getNumParticles()} ml_atoms=27 step={simulation.currentStep} E={energy}")
    if args.mm_backend == "cupotential" or args.integrator == "cupotential":
        from openmm_uma.cupotential import runtime_report

        print(runtime_report(simulation.context, require_mm=args.mm_backend == "cupotential"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("build/solvated"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--platform", choices=["Reference", "CUDA"], default="Reference")
    parser.add_argument("--mm-backend", choices=["openmm", "cupotential"], default="openmm")
    parser.add_argument("--integrator", choices=["openmm", "cupotential"], default="openmm")
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--backend", choices=["custom", "cublaslt", "cutlass"], default="cublaslt")
    parser.add_argument("--chunk-size", type=int, choices=[512, 1024, 2048, 4096], default=4096)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("Use a positive step count")
    if args.platform == "Reference":
        if "cupotential" in (args.mm_backend, args.integrator):
            parser.error("cuPotential requires --platform CUDA")
        with TemporaryDirectory() as empty:
            os.environ["OPENMM_PLUGIN_DIR"] = empty
            run(args)
        return

    gate = Path(__file__).resolve().parents[1] / "tools/approval.py"
    runpy.run_path(str(gate))["require_gpu"]()
    from openmm_uma import load_cuda_plugin

    load_cuda_plugin()
    run(args)


if __name__ == "__main__":
    main()
