"""OpenMM-ML entry point. Do not load a native library at factory discovery."""

from openmmml.mlpotential import MLPotentialImpl, MLPotentialImplFactory

from .api import MLPotential


class Factory(MLPotentialImplFactory):
    def createImpl(self, name, *, checkpoint, _source=None):
        if name != "netero-uma":
            raise ValueError("Expected the registered name 'netero-uma'")
        return _Impl(_source or MLPotential("uma", checkpoint=checkpoint))


class _Impl(MLPotentialImpl):
    def __init__(self, potential):
        self.potential = potential

    def getMLLongRange(self):
        # The caller must distinguish periodic local ML from an ML potential
        # that also supplies long-range electrostatics.
        return None

    def addForces(self, topology, system, atoms, forceGroup, *, mlLongRange=None,
                  linkAtomDistances=(), **kwargs):
        # OpenMM-ML 1.9 builds its subtractive PME force before appending
        # link sites to the outer System. Keep those new particles neutral in
        # the inner System too. Restrict this to the just-added correction.
        if mlLongRange and atoms is not None and system.getNumForces():
            import openmm

            cv = system.getForce(system.getNumForces() - 1)
            if (isinstance(cv, openmm.CustomCVForce) and cv.getEnergyFunction() == "-excludeForce"
                    and cv.getNumCollectiveVariables() == 1):
                correction = cv.getCollectiveVariable(0)
                if isinstance(correction, openmm.NonbondedForce):
                    for i in range(correction.getNumParticles(), system.getNumParticles()):
                        if not system.isVirtualSite(i):
                            raise ValueError("Missing physical atom in PME subtraction")
                        correction.addParticle(0, 1, 0)
        self.potential._add_force(topology, system, atoms, forceGroup, **kwargs)
