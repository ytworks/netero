"""Run a UMA water dimer with an optional MM water. See README.md for setup."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ML_ATOMS = [0, 1, 2, 6, 7, 8]


def water_input(mixed):
    from openmm import app, unit

    pdb = app.PDBFile(str(Path(__file__).with_name("water.pdb")))
    if mixed:
        forcefield = app.ForceField("tip3p.xml")
        mm = forcefield.createSystem(
            pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
            rigidWater=True, constraints=app.HBonds)
        import openmm

        for force in mm.getForces():
            if isinstance(force, openmm.NonbondedForce):
                force.setExceptionsUsePeriodicBoundaryConditions(True)
        return pdb.topology, mm, pdb.positions
    dimer = app.Modeller(pdb.topology, pdb.positions)
    dimer.delete([list(pdb.topology.residues())[1]])
    dimer.topology.setPeriodicBoxVectors(None)
    return dimer.topology, None, dimer.positions


def make_system(checkpoint, *, mixed=True, mm_backend="openmm", graph=True, backend="custom"):
    if mm_backend == "cupotential":
        from openmm_uma.approval import require_gpu
        require_gpu()
    from openmm_uma import MLPotential

    potential = MLPotential("uma", checkpoint=checkpoint)
    topology, mm, positions = water_input(mixed)
    options = dict(task="omol", charge=0, spin=1, graph=graph, backend=backend)
    if mixed:
        system = potential.createMixedSystem(
            topology, mm, ML_ATOMS, mlLongRange=False, mm_backend=mm_backend, **options)
    else:
        if mm_backend != "openmm":
            raise ValueError("Full-system UMA has no MM force to replace")
        system = potential.createSystem(topology, **options)
    return topology, system, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=["full", "mixed", "cupotential"], default="full")
    parser.add_argument("--platform", choices=["Reference", "CUDA"], default="Reference")
    parser.add_argument("--integrator", choices=["openmm", "cupotential"], default="openmm")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--backend", choices=["custom", "cublaslt", "cutlass"], default="custom")
    args = parser.parse_args()
    if args.platform == "CUDA" or args.mode == "cupotential" or args.integrator == "cupotential":
        from openmm_uma.approval import require_gpu
        require_gpu()
        if args.platform != "CUDA":
            parser.error("cuPotential requires --platform CUDA")
        from openmm_uma import load_cuda_plugin
        load_cuda_plugin()
    else:
        # Reference is built in. Prevent auto-loading any platform plugin.
        with TemporaryDirectory() as empty:
            os.environ["OPENMM_PLUGIN_DIR"] = empty
            run(args)
        return
    run(args)


def run(args):
    import openmm
    from openmm import app, unit
    from openmm_uma import create_integrator

    topology, system, positions = make_system(
        args.checkpoint, mixed=args.mode != "full", graph=args.graph, backend=args.backend,
        mm_backend="cupotential" if args.mode == "cupotential" else "openmm")
    integrator = create_integrator(300 * unit.kelvin, 1 / unit.picosecond, 0.1 * unit.femtosecond,
                                   backend=args.integrator, seed=42)
    simulation = app.Simulation(topology, system, integrator,
                                openmm.Platform.getPlatformByName(args.platform))
    simulation.context.setPositions(positions)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 42)
    simulation.step(args.steps)
    state = simulation.context.getState(getEnergy=True)
    print(f"{args.mode} {args.platform} step={simulation.currentStep} E={state.getPotentialEnergy()}")
    if args.mode == "cupotential":
        from openmm_uma.cupotential import runtime_report
        print(runtime_report(simulation.context))


if __name__ == "__main__":
    main()
