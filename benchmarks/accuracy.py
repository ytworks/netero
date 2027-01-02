"""Independent ML, residual MM, and total snapshot checks before timing.

Use kJ/mol and kJ/(mol nm) for the ytworks relative errors, with unit floors.
The pure UMA thresholds use eV and eV/angstrom. This module can be exercised
without importing OpenMM or any numerical library.
"""

import math


# OpenMM-ML 1.9 asepotential.py: 1 / (ase.units.kJ / ase.units.mol).
KJ_PER_EV = 96.48533288249877
ML_METRICS = ("energy_abs_ev", "energy_per_atom_ev", "force_rmse_ev_A", "force_max_ev_A")
TOTAL_ABS_METRICS = tuple("total_" + name for name in ML_METRICS)
MM_METRICS = (
    "mm_energy_relative", "mm_force_relative",
    "total_energy_relative", "total_force_relative",
    "split_energy_relative", "split_force_relative",
)


def _groups(force):
    yield force.getForceGroup()
    if hasattr(force, "getReciprocalSpaceForceGroup"):
        reciprocal = force.getReciprocalSpaceForceGroup()
        if reciprocal >= 0:
            yield reciprocal


def choose_group(forces):
    # OpenMM-ML 1.9 adds the subtractive PME CustomCVForce in group 0.
    used = {group for force in forces for group in _groups(force)}
    for group in range(1, 32):
        if group not in used:
            return group
    raise ValueError("No free force group for a separate UMA snapshot")


def verify_selection(system, group, expected, baseline):
    """Check the actual group after embedding, PME correction and MM replacement."""
    selected = [force for force in system.getForces() if group in _groups(force)]
    if len(selected) != 1:
        raise ValueError("Expected exactly one force in the ML group")
    force = selected[0]
    if baseline:
        from openmm import PythonForce

        if not isinstance(force, PythonForce):
            raise ValueError("Expected OpenMM-ML's ASE PythonForce")
        actual = list(force.getParticles())
    else:
        from openmm_uma import UmaForce

        if not UmaForce.isinstance(force):
            raise ValueError("Expected native UmaForce")
        native = UmaForce.cast(force)
        actual = [native.getParticle(i) for i in range(native.getNumParticles())]
    if actual != expected:
        raise ValueError("ML particle order or appended link atoms differ")


def physical_support(system, selected):
    """Resolve every selected link site through the force projection to real atoms."""
    visited = set()
    pending = list(selected)
    real = set()
    while pending:
        i = pending.pop()
        if i in visited:
            continue
        visited.add(i)
        if system.isVirtualSite(i):
            site = system.getVirtualSite(i)
            pending.extend(site.getParticle(j) for j in range(site.getNumParticles()))
        else:
            real.add(i)
    if not real:
        raise ValueError("No physical atoms receive ML forces")
    return sorted(real)


def snapshot(context, group, particles):
    """Capture all terms at identical coordinates before warmup, outside timing."""
    from openmm import unit

    system = context.getSystem()
    result = dict(
        ml_group=group if group is not None else -1,
        ml_particles=particles,
        ml_support=physical_support(system, particles),
        physical=[i for i in range(system.getNumParticles()) if not system.isVirtualSite(i)],
    )

    def read(name, groups):
        state = context.getState(getEnergy=True, getForces=True, groups=groups)
        kj = unit.kilojoules_per_mole
        result[name + "_energy"] = state.getPotentialEnergy().value_in_unit(kj)
        result[name + "_forces"] = state.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer)

    if group is None:
        read("ml", -1)
    else:
        read("ml", {group})
        read("mm", set(range(32)) - {group})
        read("total", -1)
    return result


def _components(forces, atoms):
    return [float(forces[i][axis]) for i in atoms for axis in range(3)]


def _rms(values):
    return math.sqrt(math.fsum(x*x for x in values) / len(values))


def _relative(energy, forces, ref_energy, ref_forces):
    energy_error = abs(energy - ref_energy) / max(1.0, abs(ref_energy))
    diff = [x-y for x, y in zip(forces, ref_forces)]
    force_error = _rms(diff) / max(1.0, _rms(ref_forces))
    return energy_error, force_error


def _absolute(actual, baseline, name, support, count):
    e, f = name + "_energy", name + "_forces"
    energy = abs(float(actual[e]) - float(baseline[e])) / KJ_PER_EV
    observed = _components(actual[f], support)
    target = _components(baseline[f], support)
    diff = [(x-y) / (10 * KJ_PER_EV) for x, y in zip(observed, target)]
    return dict(
        energy_abs_ev=energy,
        energy_per_atom_ev=energy / count,
        force_rmse_ev_A=_rms(diff),
        force_max_ev_A=max(map(abs, diff)),
    )


def compare(actual, baseline, stock):
    """Use A for absolute errors and stock MM for relative comparisons."""
    for ref in (baseline, stock):
        if (int(actual["ml_group"]) != int(ref["ml_group"]) or
                any(list(actual[k]) != list(ref[k]) for k in ("ml_particles", "ml_support", "physical"))):
            raise ValueError("Snapshot force group or selected particles differ")

    support = actual["ml_support"]
    physical = actual["physical"]
    outside = set(physical) - set(support)
    if any(x != 0 for x in _components(actual["ml_forces"], outside)):
        raise ValueError("ML force outside the selection and link parents")
    errors = _absolute(actual, baseline, "ml", support, len(actual["ml_particles"]))
    if int(actual["ml_group"]) >= 0:
        total = _absolute(actual, baseline, "total", physical, len(physical))
        errors.update(("total_" + k, v) for k, v in total.items())
        for name in ("mm", "total"):
            e, f = name + "_energy", name + "_forces"
            errors[name + "_energy_relative"], errors[name + "_force_relative"] = _relative(
                float(actual[e]), _components(actual[f], physical),
                float(stock[e]), _components(stock[f], physical),
            )
        # Count the PME subtraction exactly once in the residual, including
        # its contribution to the parent forces of any virtual site.
        summed = [x+y for x, y in zip(_components(actual["ml_forces"], physical),
                                      _components(actual["mm_forces"], physical))]
        errors["split_energy_relative"], errors["split_force_relative"] = _relative(
            float(actual["ml_energy"]) + float(actual["mm_energy"]), summed,
            float(actual["total_energy"]), _components(actual["total_forces"], physical),
        )
    if not all(map(math.isfinite, errors.values())):
        raise ValueError("Nonfinite snapshot error")
    return errors


def validate_errors(row, limits):
    """Return FP32 numerical eligibility. TF32 and Ozaki samples are advisory only."""
    mode = row.get("math_mode")
    if mode not in ("fp32", "tf32", "ozaki") or (mode != "fp32" and row["backend"] != "cublaslt"):
        raise ValueError("Unsupported UMA arithmetic or backend")
    for name in ML_METRICS + (MM_METRICS + TOTAL_ABS_METRICS if row["mixed"] else ()):
        value = row.get(name)
        if value is None or not math.isfinite(value) or value < 0:
            raise ValueError(f"Missing or nonfinite snapshot error {name}")
        if name in TOTAL_ABS_METRICS:
            # Only B keeps A's MM path. C and D use the stock relative total limits.
            if row.get("case") != "B":
                continue
            limit = limits[name.removeprefix("total_")]
        else:
            limit = limits[name]
        if value > limit and (mode == "fp32" or name.startswith("mm_")):
            raise ValueError(f"Snapshot error {name} exceeds the fixed limit")
    return mode == "fp32"
