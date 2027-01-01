"""Run a UMA water dimer with an optional MM water. See README.md for setup."""

import argparse
import os
from pathlib import Path
import runpy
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


def make_system(checkpoint, *, mixed=True, mm_backend="openmm", graph=True, backend="cublaslt",
                math_mode="fp32", chunk_size=4096):
    from openmm_uma import MLPotential

    potential = MLPotential("uma", checkpoint=checkpoint)
    topology, mm, positions = water_input(mixed)
    options = dict(task="omol", charge=0, spin=1, graph=graph, backend=backend,
                   forceGroup=5, math_mode=math_mode, chunk_size=chunk_size)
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
    parser.add_argument("--backend", choices=["custom", "cublaslt", "cutlass"], default="cublaslt")
    parser.add_argument("--chunk-size", type=int, choices=[512, 1024, 2048, 4096], default=4096)
    parser.add_argument("--math-mode", choices=["fp32", "tf32"], default="fp32",
                        help="TF32 is for separate CUDA cuBLASLt experiments only")
    args = parser.parse_args()
    if args.math_mode == "tf32" and (args.backend != "cublaslt" or args.platform != "CUDA"):
        parser.error("TF32 requires --platform CUDA --backend cublaslt")
    if args.platform != "CUDA" and "cupotential" in (args.mode, args.integrator):
        parser.error("cuPotential requires --platform CUDA")
    if args.platform == "CUDA":
        # The repository's example launcher is a development harness. The
        # installed openmm_uma API has no dependency on this checkout.
        gate = Path(__file__).resolve().parents[1] / "tools/approval.py"
        runpy.run_path(str(gate))["require_gpu"]()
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
        math_mode=args.math_mode, chunk_size=args.chunk_size,
        mm_backend="cupotential" if args.mode == "cupotential" else "openmm")
    integrator = create_integrator(300 * unit.kelvin, 1 / unit.picosecond, 0.1 * unit.femtosecond,
                                   backend=args.integrator, seed=42)
    simulation = app.Simulation(topology, system, integrator,
                                openmm.Platform.getPlatformByName(args.platform))
    simulation.context.setPositions(positions)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 42)
    simulation.step(args.steps)
    state = simulation.context.getState(getEnergy=True)
    label = "fp32" if args.math_mode == "fp32" else "tf32 (advisory only)"
    print(f"{args.mode} {args.platform} {label} chunk={args.chunk_size} "
          f"step={simulation.currentStep} E={state.getPotentialEnergy()}")
    if args.mode == "cupotential":
        from openmm_uma.cupotential import runtime_report
        print(runtime_report(simulation.context))


if __name__ == "__main__":
    main()
