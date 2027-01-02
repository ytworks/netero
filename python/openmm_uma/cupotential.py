"""Optional ytworks integration. Importing this module never loads a backend."""

from __future__ import annotations

from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path

# Keep the provenance verifier available to the isolated, stdlib-only wheel builder.
PIN = {
    "repository": "https://github.com/ytworks/cuPotential",
    "commit": "e8340254313118a7b38d2ff3f33b7a36b12ed10e",
    "patch_sha256": "fa56528013891aac93eb2d1f0d07fbdbfcdb0867289793a5a8c9396d25c36d24",
    "openmm": "8.6.1",
    "cuda_toolkit": "13.4.3",
    "arch": "sm_120",
    "runtime": "NVIDIA/cuPotential@v0.3.5",
    "python": "3.12",
    "build_tag": "1omm86",
}


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _verify_package(root):
    """Reject an ordinary distribution before its import-time dlopen."""
    manifest = root / "runtime_build.json"
    if not manifest.is_file():
        raise RuntimeError(f"Missing ytworks build record at {manifest}")
    metadata = json.loads(manifest.read_text())
    record = metadata.get("netero", {})
    for key, expected in PIN.items():
        if record.get(key) != expected:
            raise RuntimeError(f"Expected ytworks {key}={expected}, found {record.get(key)}")
    hashes = record.get("files", {})
    required = {"__init__.py", "_nvplugin.so", "nvplugin.py",
                "lib/libOpenMMNvidia.so", "lib/libOpenMMNvidiaCUDA.so"}
    runtime = list((root / "lib").glob("libcupo.so*"))
    if len(runtime) != 1 or not required.issubset(hashes):
        raise RuntimeError("Incomplete ytworks build payload")
    payload = {p.relative_to(root).as_posix() for pattern in ("*.py", "*.so", "lib/*.so*")
               for p in root.glob(pattern)}
    if payload != set(hashes):
        raise RuntimeError("ytworks files differ from the build record")
    for name in payload:
        if digest(root / name) != hashes[name]:
            raise RuntimeError(f"ytworks hash mismatch for {name}")
    if (metadata.get("library_sha256") != hashes[f"lib/{runtime[0].name}"]
            or metadata.get("plugin_library_sha256") != hashes["lib/libOpenMMNvidiaCUDA.so"]
            or metadata.get("openmm_series") != "8.6" or metadata.get("cuda_min") != "13.4"):
        raise RuntimeError("Incompatible libcupo, CUDA or OpenMM metadata")
    return record


def _mapped_libraries(root, record):
    # The ELF loader can satisfy a SONAME from LD_LIBRARY_PATH or an earlier
    # dlopen. Verify the resident objects, including the actual OpenMM core.
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].startswith("/"):
            mapped.add(Path(parts[5]))
    paths = {}
    for name in record["files"]:
        if ".so" not in name:
            continue
        path = (root / name).resolve()
        matches = {p for p in mapped if p.name == path.name}
        if matches != {path}:
            raise RuntimeError(f"Expected only {path} in process, got {matches}")
        paths[name] = str(path)
    for name in ("libOpenMM.so", "libOpenMMCUDA.so"):
        matches = [p for p in mapped if p.name == name or p.name.startswith(name + ".")]
        if len(matches) != 1 or digest(matches[0]) != record.get("openmm_files", {}).get(name):
            raise RuntimeError(f"Loaded {name} does not match the linked OpenMM build: {matches}")
        paths[name] = str(matches[0])
    return paths


def _load():
    spec = find_spec("nv_openmm_plugin")
    if not spec or not spec.origin:
        raise RuntimeError("Install the wheel built from ytworks with tools/cupo/build.py")
    module = Path(spec.origin).resolve()
    record = _verify_package(module.parent)
    import openmm as mm
    if (mm.version.short_version != PIN["openmm"]
            or mm.Platform.getOpenMMVersion() != PIN["openmm"]):
        raise RuntimeError("cuPotential requires the locked Python and native OpenMM 8.6.1")
    import nv_openmm_plugin as nv
    # Upstream catches loader errors during import. Demand its actual SWIG API.
    swig = nv._load()
    if Path(swig.__file__).resolve() != module.parent / "nvplugin.py":
        raise RuntimeError("SWIG wrapper was loaded from a different cuPotential package")
    if not hasattr(swig.NonbondedForce, "getGraphReplayCount"):
        raise RuntimeError("Loaded cuPotential lacks the reviewed graph counters")
    paths = _mapped_libraries(module.parent, record)
    return mm, nv, dict(record, module=str(module), libraries=paths)


def _unsupported(force, mm):
    if type(force) is mm.NonbondedForce:
        if force.getNonbondedMethod() not in (mm.NonbondedForce.PME, mm.NonbondedForce.LJPME):
            return "standard conversion needs PME or LJPME"
        if not force.getIncludeDirectSpace():
            return "reciprocal-only force, adding a full replacement would duplicate direct space"
        if force.getReciprocalSpaceForceGroup() not in (-1, force.getForceGroup()):
            return "direct and reciprocal evaluations use different groups"
        if force.getEwaldErrorTolerance() != 5e-4:
            return "source Ewald tolerance differs from the supported 5e-4"
        if force.getNumExceptions() and not force.getExceptionsUsePeriodicBoundaryConditions():
            return "nonperiodic exception corrections may differ for wrapped pairs"
        if force.getNonbondedMethod() == mm.NonbondedForce.LJPME and force.getUseSwitchingFunction():
            return "LJPME with switching is unsupported"
    elif type(force) is mm.CustomNonbondedForce:
        if force.getNonbondedMethod() != mm.CustomNonbondedForce.CutoffPeriodic:
            return "custom conversion needs CutoffPeriodic"
        if (force.getNumInteractionGroups() or force.getNumTabulatedFunctions()
                or force.getNumComputedValues() or force.getNumEnergyParameterDerivatives()):
            return "custom groups, tables, computed values or energy derivatives"
    else:
        return "outside nonbonded replacement"
    return None


def _typename(obj):
    return f"{type(obj).__module__}.{type(obj).__name__}"


def _split_ljpme(force, mm):
    """Keep OpenMM's separate dispersion grid, including all live offsets."""
    # ytworks shares the Coulomb grid for both lattice sums. Stock OpenMM
    # sizes them independently, which changes energies at the same tolerance.
    charge = mm.XmlSerializer.clone(force)
    lj = mm.XmlSerializer.clone(force)
    charge.setNonbondedMethod(mm.NonbondedForce.PME)
    charge.setUseDispersionCorrection(False)
    has_charge = False
    for i in range(force.getNumParticles()):
        q, sigma, epsilon = force.getParticleParameters(i)
        has_charge |= q != 0*q
        charge.setParticleParameters(i, q, sigma, 0)
        lj.setParticleParameters(i, 0, sigma, epsilon)
    # Keep even the zeroed exceptions: the same pairs must be excluded from
    # both ordinary direct interactions and their reciprocal corrections.
    for i in range(force.getNumExceptions()):
        a, b, qq, sigma, epsilon = force.getExceptionParameters(i)
        has_charge |= qq != 0*qq
        charge.setExceptionParameters(i, a, b, qq, sigma, 0)
        lj.setExceptionParameters(i, a, b, 0, sigma, epsilon)
    for i in range(force.getNumParticleParameterOffsets()):
        name, atom, dq, ds, de = force.getParticleParameterOffset(i)
        has_charge |= dq != 0
        charge.setParticleParameterOffset(i, name, atom, dq, 0, 0)
        lj.setParticleParameterOffset(i, name, atom, 0, ds, de)
    for i in range(force.getNumExceptionParameterOffsets()):
        name, pair, dqq, ds, de = force.getExceptionParameterOffset(i)
        has_charge |= dqq != 0
        charge.setExceptionParameterOffset(i, name, pair, dqq, 0, 0)
        lj.setExceptionParameterOffset(i, name, pair, 0, ds, de)
    if not has_charge:
        return None, force
    return charge, lj


def _replace(system, mm, nv):
    """Prepare all replacements before transferring SWIG ownership to System."""
    pending = {}
    rows = []
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        if isinstance(force, nv.NonbondedForce):
            raise ValueError("Apply cuPotential once to a split stock System")
        row = {"index": i, "type": _typename(force), "name": force.getName(),
               "group": force.getForceGroup()}
        rows.append(row)
        reason = _unsupported(force, mm)
        if reason:
            row["kept"] = reason
            continue
        lj = None
        if type(force) is mm.NonbondedForce and force.getNonbondedMethod() == force.LJPME:
            force, lj = _split_ljpme(force, mm)
            if force is None:
                row["kept"] = "LJPME has no electrostatic contribution to transfer"
                continue
        try:
            if type(force) is mm.NonbondedForce:
                # Do not use the converting constructor's Prolate default.
                new = nv.NonbondedForce(force, nv.NonbondedForce.AutoBoxSafety,
                                        nv.NonbondedForce.PME)
                new.setDispersionCorrectionFollowsParameters(False)
                row["splitting"] = "Ewald"
            else:
                new = nv.NonbondedForce(force)
        except Exception as exc:
            # A pinned alpha or mesh, for instance, can only be evaluated by
            # stock OpenMM. Keep the original complete force and its settings.
            if not str(exc).startswith(("NonbondedForce:", "CustomNonbondedForce:")):
                raise
            row["kept"] = str(exc)
            continue
        pending[i] = (new, lj)
        row["replacement"] = _typename(new)
    if not pending:
        raise RuntimeError(f"No compatible ytworks MM replacement: {rows}")
    # Append first. Removing in descending order leaves untouched forces in order.
    original = system.getNumForces()
    try:
        for i, (replacement, lj) in pending.items():
            index = system.addForce(replacement)
            rows[i]["new_index"] = index - len(pending)
            if lj is not None:
                rows[i]["lj_index"] = system.addForce(lj) - len(pending)
                rows[i]["electrostatics"] = "ytworks PME"
                rows[i]["lennard_jones"] = "OpenMM LJPME with original dispersion grid"
    except Exception:
        while system.getNumForces() > original:
            system.removeForce(system.getNumForces() - 1)
        raise
    for index in reversed(pending):
        system.removeForce(index)
    return rows


def apply_cupotential(system):
    """Replace supported MM terms in place after ML exclusion and before Context."""
    mm, nv, provenance = _load()
    report = {"forces": _replace(system, mm, nv), "build": provenance}
    system.cupotential_report = report
    return report


def create_integrator(temperature, friction, step_size, *, backend="openmm", seed=0,
                      constraint_tolerance=1e-5):
    """LangevinMiddle with unchanged external CMMotionRemover policy."""
    if backend == "openmm":
        import openmm as mm
        integrator = mm.LangevinMiddleIntegrator(temperature, friction, step_size)
    elif backend == "cupotential":
        _, nv, _ = _load()
        integrator = nv.LangevinMiddleIntegrator(temperature, friction, step_size, comFrequency=0)
        if not isinstance(integrator, nv._load().LangevinMiddleIntegrator):
            raise RuntimeError("Expected the ytworks LangevinMiddle integrator")
    else:
        raise ValueError(f"Unknown integrator backend {backend!r}")
    integrator.setRandomNumberSeed(seed)
    integrator.setConstraintTolerance(constraint_tolerance)
    return integrator


def runtime_report(context, *, require_mm=True):
    """Capture outside timed regions, after a completed evaluation."""
    _, nv, provenance = _load()
    system = context.getSystem()
    forces = []
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        row = {"index": i, "type": _typename(force), "name": force.getName()}
        if isinstance(force, nv.NonbondedForce):
            row.update(evaluations=force.getEvaluationCount(context),
                       captures=force.getGraphCaptureCount(context),
                       replays=force.getGraphReplayCount(context))
        forces.append(row)
    if require_mm and not any(row.get("evaluations", 0) for row in forces):
        raise RuntimeError("No ytworks nonbonded force has executed in this Context")
    integrator = context.getIntegrator()
    switches = ("CUPO_PLUGIN_BONDED", "CUPO_PLUGIN_CUDA_GRAPH", "CUPO_PLUGIN_WHOLE_STEP_GRAPH",
                "CUPO_OPENMM_PLUGIN_RNG_SEED", "CUPO_OPENMM_STOCK_FORCE_DETERMINISTIC_FORCES")
    report = {"build": provenance, "forces": forces, "integrator": _typename(integrator),
              "environment": {key: os.environ.get(key) for key in switches}}
    if isinstance(integrator, nv._load().LangevinMiddleIntegrator):
        report.update(whole_captures=integrator.getWholeStepGraphCaptureCount(),
                      whole_replays=integrator.getWholeStepGraphReplayCount())
    return report
