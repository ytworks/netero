"""Public system builders. All per-step work belongs to the native Force."""

from operator import index
from pathlib import Path


def _selection(atoms, count):
    selected = list(range(count)) if atoms is None else [index(i) for i in atoms]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("UMA selection must be nonempty and contain no duplicates")
    if min(selected) < 0 or max(selected) >= count:
        raise IndexError("UMA particle is outside the topology")
    return selected


def _cache_budget(value):
    message = "geometry_cache_mib must be an integer from 0 through 2147483647"
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        mib = index(value)
    except TypeError as exc:
        raise ValueError(message) from exc
    if not 0 <= mib <= 2**31-1:
        raise ValueError(message)
    return mib


def split_with_virtual_sites(potential, topology, system, atoms, *, returnInfo=True, **options):
    """Run OpenMM-ML 1.9 mechanical embedding with MM-only extra particles.

    Both addLinkAtomSites and the ASE adapter inspect *all* atom elements.
    Give only the topology copy a marker for MM sites. No marker is allowed
    in either the ML atom list or the calculation of a link bond length.
    """
    from importlib.metadata import version

    if version("openmmml") != "1.9":
        raise RuntimeError("Mixed UMA requires OpenMM-ML 1.9")
    if topology.getNumAtoms() != system.getNumParticles():
        raise ValueError("Topology and MM System particle counts differ")
    particles = _selection(atoms, topology.getNumAtoms())
    sites = {atom.index for atom in topology.atoms() if atom.element is None}
    if sites:
        from copy import deepcopy
        from types import SimpleNamespace
        from openmm import unit

        selected = set(particles)
        for i in sorted(sites):
            if (i in selected or not system.isVirtualSite(i)
                    or system.getParticleMass(i).value_in_unit(unit.dalton) != 0):
                raise ValueError(f"Elementless particle {i} must be a massless MM virtual site")
        for a, b in topology.bonds():
            if ((a.index in sites and b.index in selected)
                    or (b.index in sites and a.index in selected)):
                raise ValueError("An elementless MM virtual site cannot be a link bond endpoint")
        topology = deepcopy(topology)
        for atom in topology.atoms():
            if atom.index in sites:
                atom.element = SimpleNamespace(atomic_number=0)

    info = potential.createMixedSystem(topology, system, particles, embedding="mechanical",
                                       returnInfo=True, **options)
    from .ml import fix_ml_nonbonded_offsets

    fix_ml_nonbonded_offsets(
        info["system"], [info["oldToNew"][i] for i in particles], bool(options.get("mlLongRange"))
    )
    if sites:
        output = list(info["topology"].atoms())
        for i in sites:
            j = info["oldToNew"][i]
            if not info["system"].isVirtualSite(j) or output[j].element.atomic_number != 0:
                raise ValueError("MM virtual site was not preserved by mechanical embedding")
            output[j].element = None
    return info if returnInfo else info["system"]


class MLPotential:
    """A reusable NETUMA02 model. Each System selects its atoms and conditions."""

    def __init__(self, name, *, checkpoint):
        from hashlib import file_digest

        if name != "uma":
            raise ValueError("Expected the native model name 'uma'")
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        with self.checkpoint.open("rb") as model:
            if model.read(8) != b"NETUMA02":
                raise ValueError("Expected NETUMA02. Reconvert the original UMA checkpoint.")
            model.seek(0)
            self.sha256 = file_digest(model, "sha256").hexdigest()

    def _add_force(self, topology, system, atoms, group, *, task, charge, spin,
                   graph=True, backend="cublaslt", periodic=None, math_mode="fp32", chunk_size=4096,
                   geometry_cache_mib=256):
        from .native import UmaForce

        ordered = list(topology.atoms())
        particles = _selection(atoms, len(ordered))
        if any(ordered[i].element is None for i in particles):
            raise ValueError("Each ML particle, including link atoms, needs a chemical element")
        numbers = [ordered[i].element.atomic_number for i in particles]
        if periodic is None:
            periodic = topology.getPeriodicBoxVectors() is not None
        if not periodic and system.usesPeriodicBoundaryConditions():
            raise ValueError("Periodic MM cannot be combined with nonperiodic UMA. "
                             "Provide a periodic topology and enable periodic UMA.")
        force = UmaForce(str(self.checkpoint), numbers, particles, task, index(charge), index(spin),
                         periodic, graph, backend, self.sha256, math_mode, index(chunk_size),
                         _cache_budget(geometry_cache_mib))
        force.setForceGroup(index(group))
        system.addForce(force)

    def createSystem(self, topology, removeCMMotion=True, *, task, charge, spin,
                     graph=True, backend="cublaslt", forceGroup=0, periodic=None,
                     math_mode="fp32", chunk_size=4096, geometry_cache_mib=256):
        """Create an all-UMA System in OpenMM units. TF32 is an explicit CUDA-only option.

        geometry_cache_mib bounds extra per-Context geometry storage for this
        Force. A zero budget still allows reuse within a single edge chunk.
        """
        import openmm

        system = openmm.System()
        box = topology.getPeriodicBoxVectors()
        if box is not None:
            system.setDefaultPeriodicBoxVectors(*box)
        elif periodic:
            raise ValueError("Periodic UMA requires a cell in the topology")
        for atom in topology.atoms():
            if atom.element is None:
                raise ValueError("Full-system UMA requires chemical elements for every atom")
            system.addParticle(atom.element.mass)
        self._add_force(topology, system, None, forceGroup, task=task, charge=charge, spin=spin,
                        graph=graph, backend=backend, periodic=periodic, math_mode=math_mode,
                        chunk_size=chunk_size, geometry_cache_mib=geometry_cache_mib)
        if removeCMMotion:
            system.addForce(openmm.CMMotionRemover())
        return system

    def createMixedSystem(self, topology, system, atoms, removeConstraints=True, forceGroup=0,
                          *, task, charge, spin, mlLongRange=None, mm_backend="openmm",
                          graph=True, backend="cublaslt", periodic=None,
                          math_mode="fp32", chunk_size=4096, geometry_cache_mib=256,
                          linkAtomDistances=(), returnInfo=False):
        """Apply OpenMM-ML 1.9 mechanical embedding before optional MM replacement.

        Use returnInfo=True to obtain the new topology and oldToNew atom map
        when crossing a covalent boundary. Link hydrogens follow the selected
        atoms in the native model input. geometry_cache_mib has the same
        per-Force, per-Context meaning as in createSystem().
        """
        if mm_backend not in ("openmm", "cupotential"):
            raise ValueError("mm_backend must be 'openmm' or 'cupotential'")
        from openmmml import MLPotential as RegisteredPotential

        potential = RegisteredPotential("netero-uma", checkpoint=self.checkpoint, _source=self)
        # MechanicalEmbedding clones the original MM system, removes boundary
        # terms and adds caps before calling the registered addForces hook.
        # OpenMM-ML removes internal constraints only after that hook returns.
        info = split_with_virtual_sites(
            potential, topology, system, atoms, removeConstraints=removeConstraints,
            forceGroup=forceGroup, returnInfo=True,
            task=task, charge=charge, spin=spin, mlLongRange=mlLongRange,
            graph=graph, backend=backend, periodic=periodic, linkAtomDistances=linkAtomDistances,
            math_mode=math_mode, chunk_size=chunk_size, geometry_cache_mib=geometry_cache_mib)
        if mm_backend == "cupotential":
            from .cupotential import apply_cupotential
            info["cupotential_report"] = apply_cupotential(info["system"])
        return info if returnInfo else info["system"]
