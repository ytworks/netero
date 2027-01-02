"""Exercise CLI settings on real Reference Contexts using the installed wheel."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

if not os.getenv("OPENMM_PLUGIN_DIR") or any(Path(os.environ["OPENMM_PLUGIN_DIR"]).iterdir()):
    raise RuntimeError("Set OPENMM_PLUGIN_DIR to an empty directory for Reference-only tests")

from openmm import app, unit
from openmm_uma import UmaForce
from examples import simulation, solvated


class ExampleIntegration(unittest.TestCase):
    def test_timestep_cache_and_virtual_site_initialization(self):
        model = os.environ["NETERO_TEST_MODEL"]
        inputs = os.environ.get("NETERO_SOLVATED_INPUTS", "build/solvated")
        launchers = ((simulation, [model]), (simulation, [model, "--mode", "mixed"]),
                     (solvated, ["--checkpoint", model, "--case", "ligand", "--inputs", inputs]))
        real_simulation = app.Simulation
        simulations = []

        def capture(*args, **kwargs):
            sim = real_simulation(*args, **kwargs)
            sim.context = Mock(wraps=sim.context)
            simulations.append(sim)
            return sim

        for example, required in launchers:
            argv = [example.__file__, *required, "--fs", "1.0", "--geometry-cache-mib", "0",
                    "--math-mode", "fp32", "--steps", "1"]
            with self.subTest(argv=argv), patch.object(sys, "argv", argv), patch.dict(os.environ), \
                    patch.object(app, "Simulation", capture), redirect_stdout(io.StringIO()) as out:
                example.main()
                sim = simulations.pop()
                force, = (UmaForce.cast(f) for f in sim.system.getForces() if UmaForce.isinstance(f))
                self.assertEqual(force.getGeometryCacheMiB(), 0)
                self.assertEqual(force.getMathMode(), "fp32")
                self.assertAlmostEqual(sim.integrator.getStepSize().value_in_unit(unit.femtosecond), 1.0)
                self.assertEqual([c[0] for c in sim.context.method_calls[:3]],
                                 ["setPositions", "computeVirtualSites", "setVelocitiesToTemperature"])
                self.assertEqual(sim.currentStep, 1)
                self.assertIn("Reference fp32", out.getvalue())
                self.assertIn("geometry_cache_mib=0", out.getvalue())
                self.assertIn("fs=1.0", out.getvalue())
