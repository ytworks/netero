"""Run a UMA water dimer with an optional MM water. See README.md for setup."""

import argparse
from pathlib import Path

if __name__ == "__main__" and not __package__:
    from _cli import launch, settings
else:
    from examples._cli import launch, settings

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


def make_system(checkpoint, *, mixed=True, mm_backend="openmm", graph=True, backend="cublaslt",
                math_mode="fp32", chunk_size=4096, geometry_cache_mib=256):
    from openmm_uma import MLPotential

    potential = MLPotential("uma", checkpoint=checkpoint)
    topology, mm, positions = water_input(mixed)
    options = dict(task="omol", charge=0, spin=1, graph=graph, backend=backend,
                   forceGroup=5, math_mode=math_mode, chunk_size=chunk_size,
                   geometry_cache_mib=geometry_cache_mib)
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
    launch(parser, run)


def run(args):
    import openmm
    from openmm import app, unit
    from openmm_uma import create_integrator

    topology, system, positions = make_system(
        args.checkpoint, mixed=args.mode != "full", graph=args.graph, backend=args.backend,
        math_mode=args.math_mode, chunk_size=args.chunk_size, geometry_cache_mib=args.geometry_cache_mib,
        mm_backend="cupotential" if args.mode == "cupotential" else "openmm")
    integrator = create_integrator(300 * unit.kelvin, 1 / unit.picosecond, args.fs * unit.femtosecond,
                                   backend=args.integrator, seed=42)
    simulation = app.Simulation(topology, system, integrator,
                                openmm.Platform.getPlatformByName(args.platform))
    simulation.context.setPositions(positions)
    simulation.context.computeVirtualSites()
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 42)
    simulation.step(args.steps)
    state = simulation.context.getState(getEnergy=True)
    print(f"{args.mode} {args.platform} {settings(args)} "
          f"step={simulation.currentStep} E={state.getPotentialEnergy()}")
    if args.mode == "cupotential":
        from openmm_uma.cupotential import runtime_report
        print(runtime_report(simulation.context))


if __name__ == "__main__":
    main()
