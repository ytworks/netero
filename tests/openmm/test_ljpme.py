"""Check the LJPME split against unsplit OpenMM on the Reference platform."""
import os
from pathlib import Path
import unittest

if not os.getenv("OPENMM_PLUGIN_DIR") or any(Path(os.environ["OPENMM_PLUGIN_DIR"]).iterdir()):
    raise RuntimeError("Set OPENMM_PLUGIN_DIR to an empty directory for Reference-only tests")

import numpy as np
import openmm as mm
from openmm import unit
from openmm_uma import cupotential


POSITIONS = [(0.15, 0.2, 0.25), (0.35, 0.5, 0.2), (3.98, 0.58, 0.33),
             (3.72, 0.2, 0.25), (0.65, 0.3, 0.4), (3.56, 0.6, 0.45)]


def source_force(offsets):
    force = mm.NonbondedForce()
    force.setNonbondedMethod(force.LJPME)
    force.setCutoffDistance(0.95)
    force.setEwaldErrorTolerance(5e-4)
    force.setUseDispersionCorrection(False)
    force.setExceptionsUsePeriodicBoundaryConditions(True)
    force.setForceGroup(3)
    for i in range(len(POSITIONS)):
        force.addParticle(0.04 * (-1)**i, 0.26 + 0.005*i, 0.15 + 0.01*i)
    pair = force.addException(0, 3, -0.0005, 0.25, 0.04)  # periodic 1–4
    force.addException(1, 2, 0, 0.3, 0)  # exclusion
    force.addException(1, 4, -0.0007, 0.26, 0)  # electrostatics only
    if offsets:
        force.addGlobalParameter("coupling", 0.2)
        force.addGlobalParameter("dispersion", 0.3)
        force.addParticleParameterOffset("coupling", 3, 0.02, 0.015, 0.03)
        force.addExceptionParameterOffset("coupling", pair, 0.0002, 0.01, 0.01)
        force.addParticleParameterOffset("dispersion", 5, 0, 0.018, 0.04)
    return force


def context(*forces):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in np.eye(3) * 4))
    for _ in POSITIONS:
        system.addParticle(12)
    for force in forces:
        system.addForce(force)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(POSITIONS)
    return ctx


class LJPMESplitTests(unittest.TestCase):
    def test_untransferable_dispersion_only_source_is_not_counted(self):
        source = source_force(False)
        for i in range(source.getNumParticles()):
            source.setParticleParameters(i, 0, 0.26, 0.15)
        for i in range(source.getNumExceptions()):
            a, b, _, sigma, epsilon = source.getExceptionParameters(i)
            source.setExceptionParameters(i, a, b, 0, sigma, epsilon)
        source.addGlobalParameter("scale", 0.0)
        source.addParticleParameterOffset("scale", 2, 0, 0.01, 0.02)
        self.assertEqual(cupotential._split_ljpme(source, mm), (None, source))
        source.addExceptionParameterOffset("scale", 0, 0.001, 0, 0)
        charge, lj = cupotential._split_ljpme(source, mm)
        self.assertEqual(charge.getExceptionParameterOffset(0)[2], 0.001)
        self.assertEqual(lj.getExceptionParameterOffset(0)[2], 0)

    def test_split_keeps_source_exclusions_and_force_group(self):
        source = source_force(True)
        saved = mm.XmlSerializer.serialize(source)
        charge, lj = cupotential._split_ljpme(source, mm)
        self.assertEqual(mm.XmlSerializer.serialize(source), saved)
        self.assertEqual(charge.getNonbondedMethod(), source.PME)
        self.assertEqual(lj.getNonbondedMethod(), source.LJPME)
        for force in (charge, lj):
            self.assertEqual(force.getForceGroup(), 3)
            self.assertTrue(force.getExceptionsUsePeriodicBoundaryConditions())
            self.assertEqual(force.getCutoffDistance(), source.getCutoffDistance())
            self.assertEqual(force.getNumExceptions(), source.getNumExceptions())
            self.assertFalse(force.getUseDispersionCorrection())
        for i in range(source.getNumParticles()):
            self.assertEqual(charge.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole), 0)
            self.assertEqual(lj.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge), 0)

    def test_reference_energy_and_forces_match_at_zero_and_live_offsets(self):
        for offsets in (False, True):
            source = source_force(offsets)
            charge, lj = cupotential._split_ljpme(source, mm)
            split = context(charge, lj)
            stock = context(source)
            self.assertEqual(source.getLJPMEParametersInContext(stock),
                             lj.getLJPMEParametersInContext(split))
            values = [(0, 0), (0.2, 0.3), (0.8, 0.3), (0.8, 1), (0, 0)] if offsets else [(0, 0)]
            for coupling, dispersion in values:
                with self.subTest(offsets=offsets, coupling=coupling, dispersion=dispersion):
                    if offsets:
                        for ctx in (stock, split):
                            ctx.setParameter("coupling", coupling)
                            ctx.setParameter("dispersion", dispersion)
                    a, b = (ctx.getState(getEnergy=True, getForces=True, groups={3})
                            for ctx in (stock, split))
                    kj = unit.kilojoule_per_mole
                    self.assertAlmostEqual(a.getPotentialEnergy().value_in_unit(kj),
                                           b.getPotentialEnergy().value_in_unit(kj), delta=1e-10)
                    np.testing.assert_allclose(
                        a.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer),
                        b.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer),
                        rtol=0, atol=1e-10)
