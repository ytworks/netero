"""OpenMM-ML entry point. Do not load a native library at factory discovery."""

from .api import MLPotential


def fix_link_pme(system):
    """Pad OpenMM-ML 1.9's newly added PME subtraction for appended link sites.

    Call after a mechanical split with mlLongRange=True, before adding any
    other forces. The ASE path has already appended its PythonForce, while
    the native path invokes this helper just before adding its UMA force.
    """
    import openmm

    index = system.getNumForces() - 1
    if index >= 0 and isinstance(system.getForce(index), openmm.PythonForce):
        index -= 1
    if index < 0:
        return
    cv = system.getForce(index)
    if not (isinstance(cv, openmm.CustomCVForce) and cv.getEnergyFunction() == "-excludeForce"
            and cv.getNumCollectiveVariables() == 1 and cv.getCollectiveVariableName(0) == "excludeForce"):
        return
    correction = cv.getCollectiveVariable(0)
    if not (isinstance(correction, openmm.NonbondedForce)
            and correction.getNonbondedMethod() == openmm.NonbondedForce.PME):
        return
    # 1.9 builds the inner PME NonbondedForce before adding the link sites
    # to the outer System. Only two-parent LocalCoordinatesSite caps belong
    # in this correction. Check the entire suffix before mutating it.
    missing = range(correction.getNumParticles(), system.getNumParticles())
    for i in missing:
        site = system.getVirtualSite(i) if system.isVirtualSite(i) else None
        if not isinstance(site, openmm.LocalCoordinatesSite) or site.getNumParticles() != 2:
            raise ValueError("Missing non-link particle in PME subtraction")
    for i in missing:
        correction.addParticle(0, 1, 0)


def fix_ml_nonbonded_offsets(system, ml_atoms, ml_long_range=False):
    """Neutralize surviving ML-ML exception offsets and sync ML PME charge offsets.

    OpenMM-ML 1.9 replaces ML-ML exception base parameters with (0, 1, 0) but
    leaves ExceptionParameterOffsets attached to those exception indices. When
    mlLongRange=True, its subtractive PME CustomCVForce also freezes initial ML
    charges and omits ML ParticleParameterOffsets. Call idempotently after the
    mechanical split on both native and ASE systems.
    """
    import openmm

    ml_set = set(ml_atoms)
    if not ml_set:
        return
    nonbonded = [system.getForce(i) for i in range(system.getNumForces())
                 if isinstance(system.getForce(i), openmm.NonbondedForce)]
    for nb in nonbonded:
        for k in range(nb.getNumExceptionParameterOffsets()):
            param, ex_idx, dqq, dsigma, deps = nb.getExceptionParameterOffset(k)
            p1, p2, *_ = nb.getExceptionParameters(ex_idx)
            if p1 in ml_set and p2 in ml_set and (dqq != 0 or dsigma != 0 or deps != 0):
                nb.setExceptionParameterOffset(k, param, ex_idx, 0.0, 0.0, 0.0)

    if not ml_long_range:
        return
    pme_methods = (openmm.NonbondedForce.PME, openmm.NonbondedForce.LJPME)
    pme_with_ml_q_offsets = []
    for nb in nonbonded:
        if nb.getNonbondedMethod() not in pme_methods:
            continue
        offsets = []
        for k in range(nb.getNumParticleParameterOffsets()):
            param, atom, dq, _ds, _de = nb.getParticleParameterOffset(k)
            if atom in ml_set and dq != 0:
                offsets.append((param, atom, dq))
        if offsets:
            pme_with_ml_q_offsets.append((nb, offsets))
    if not pme_with_ml_q_offsets:
        return

    cvs = []
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if (isinstance(f, openmm.CustomCVForce) and f.getEnergyFunction() == "-excludeForce"
                and f.getNumCollectiveVariables() == 1 and f.getCollectiveVariableName(0) == "excludeForce"):
            corr = f.getCollectiveVariable(0)
            if isinstance(corr, openmm.NonbondedForce) and corr.getNonbondedMethod() == openmm.NonbondedForce.PME:
                cvs.append((f, corr))
    if len(pme_with_ml_q_offsets) != 1 or len(cvs) != 1:
        raise ValueError("Unsupported ML particle charge offsets with mlLongRange=True")

    nb, offsets = pme_with_ml_q_offsets[0]
    cv, correction = cvs[0]
    defaults = {nb.getGlobalParameterName(i): nb.getGlobalParameterDefaultValue(i)
                for i in range(nb.getNumGlobalParameters())}
    cv_params = {cv.getGlobalParameterName(i) for i in range(cv.getNumGlobalParameters())}
    corr_params = {correction.getGlobalParameterName(i) for i in range(correction.getNumGlobalParameters())}
    corr_offsets = {
        (p, a, float(dq), float(ds), float(de))
        for p, a, dq, ds, de in (
            correction.getParticleParameterOffset(k) for k in range(correction.getNumParticleParameterOffsets())
        )
    }
    for param, atom, dq in offsets:
        if param not in cv_params:
            cv.addGlobalParameter(param, defaults[param])
            cv_params.add(param)
        if param not in corr_params:
            correction.addGlobalParameter(param, defaults[param])
            corr_params.add(param)
        entry = (param, atom, float(dq), 0.0, 0.0)
        if entry not in corr_offsets:
            correction.addParticleParameterOffset(param, atom, dq, 0.0, 0.0)
            corr_offsets.add(entry)


def Factory():
    """Construct the registered factory only during OpenMM-ML discovery.

    Importing openmmml at module scope re-enters this module through the
    registry if a caller imports the standalone PME helper first.
    """
    from openmmml.mlpotential import MLPotentialImpl, MLPotentialImplFactory

    class UmaFactory(MLPotentialImplFactory):
        def createImpl(self, name, *, checkpoint, _source=None):
            if name != "netero-uma":
                raise ValueError("Expected the registered name 'netero-uma'")
            return UmaModel(_source or MLPotential("uma", checkpoint=checkpoint))

    class UmaModel(MLPotentialImpl):
        def __init__(self, potential):
            self.potential = potential

        def addForces(self, topology, system, atoms, forceGroup, *, mlLongRange=None,
                      linkAtomDistances=(), **kwargs):
            if mlLongRange and atoms is not None and system.usesPeriodicBoundaryConditions():
                fix_link_pme(system)
            if atoms is not None:
                fix_ml_nonbonded_offsets(system, atoms, bool(mlLongRange))
            self.potential._add_force(topology, system, atoms, forceGroup, **kwargs)

    return UmaFactory()
