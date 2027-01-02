"""Print the GPU inventory or, only after owner review, run the verification suite."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from .runner import ROOT, LIMITS, hardware, authorize, environment
from .manifest import sha, verify_model

SUITES = ("tests/gpu/test_native_gpu.py", "tests/cupo/test_gpu.py")
OFFICIAL = SUITES[0] + "::test_official_ef"
CHECKS = ("memcheck", "racecheck", "synccheck", "initcheck")
EXPECTATIONS = {
    "test_official_ef": "official CPU E/F and matching checkpoint",
    "test_backend_graph": "Reference E/F for graph and eager with replay counters",
    "test_separate_bias": "cuBLASLt separate-bias plan count survives reuse, FP32 parity and finite advisory TF32",
    "test_invalid_coordinates_recover": "reject invalid coordinates without force contamination, recover same Context",
    "test_isolated_lookup_recovery": "synthetic nonperiodic UMA-M isolated lookup rejects invalid coordinates and recovers",
    "test_atom_reordering": "real remap and invariant source atom forces",
    "test_capacity_and_neighbors": "overflow, minimum-image and multi-image search without lost edges",
    "test_partial_and_rollback": "ML/MM additivity and restoration after box trial",
    "test_dynamics": "conservation, constraints and restart",
    "test_context_isolation_and_xml": "independent graph state and serialized model identity",
    "test_chunk_boundary": "active-edge reuse at the chunk boundary and zero edges, graph and eager",
    "test_multichunk_geometry": "full, partial and zero extra geometry budgets and forced recomputation match Reference and counters",
    "test_isolated_after_periodic": "single atom retains no stale periodic images",
    "test_force_only_no_host_sync": "no steady force-only host synchronization, fallback or recapture",
    "test_generic_model_contexts": "one NETUMA02 model across compositions, task, charge and spin",
    "test_tf32_advisory": "explicit cuBLASLt TF32, report finite differences separately",
    "test_while_multichunk_17": "16-chunk static vs 17-chunk WHILE graph capture, replay and Reference parity",
    "test_ozaki_advisory": "strict FP32 uses zero Ozaki plans; explicit cuBLASLt Ozaki matches Reference E/F",
    "test_bucket_boundary_oscillation": "device-predicated edge GEMMs match Reference across edge-count boundaries with zero host syncs and zero recaptures",
    "test_ccma_boundary": "checkpoint restore and replay boundary at 1024",
    "test_constraints": "equivalent constrained integration and error per bond",
    "test_ccma_npt": "volume moves and constraint tolerance",
    "test_nonbonded": "actual nonbonded evaluations and stock PME parity",
    "test_combined_graph": "both component graphs, zero whole-step captures",
}


def inventory():
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-p", "no:cacheprovider", "-q", *SUITES]
    result = subprocess.check_output(
        cmd, text=True, env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    )
    ids = [s.strip() for s in result.splitlines() if "::" in s]
    if len(ids) != 48 or len(set(ids)) != len(ids):
        raise ValueError("GPU inventory changed, audit the test catalog")
    return [{"id": i, "expect": EXPECTATIONS[i.split("::")[-1].split("[")[0]]} for i in ids]


def execution_order(plan):
    """Exercise the nested WHILE/IF graphs immediately after the official preflight."""
    ids = [row["id"] for row in plan]
    first = [f"{SUITES[0]}::test_chunk_boundary[{k}]" for k in (512, 1024, 2048, 4096)]
    first.append(SUITES[0] + "::test_multichunk_geometry")
    for node in [OFFICIAL, *first]:
        if node not in ids:
            raise ValueError(f"Missing priority GPU test: {node}")
    return first + [node for node in ids if node not in first]


def native_hashes():
    import importlib.metadata as md
    from importlib.util import find_spec

    outputs = {}
    for dist_name, package in [
        ("openmm-uma", "openmm_uma"),
        ("nv-openmm-plugin", "nv_openmm_plugin"),
        ("openmm", "openmm"),
        ("openmmml", "openmmml"),
    ]:
        spec = find_spec(package)
        if (
            not spec
            or not spec.origin
            or Path(spec.origin).resolve()
            != Path(md.distribution(dist_name).locate_file(package + "/__init__.py")).resolve()
        ):
            raise ValueError(f"Unexpected module path for {package}")
    for name in ("openmm-uma", "nv-openmm-plugin", "openmm", "openmm-cuda-13", "openmmml"):
        dist = md.distribution(name)
        for item in dist.files or []:
            if ".so" in item.name or item.suffix == ".py":
                outputs[str(item)] = sha(dist.locate_file(item))
    from tools.artifact import verify

    record = json.loads((ROOT / "build/offline/provenance.json").read_text())
    verify(record, outputs)
    outputs["wheel_sha256"] = record["wheel_sha256"]
    return outputs


def validate(path):
    authorize()
    inputs = {
        k: Path(os.environ["NETERO_GPU_" + k]).resolve(strict=True) for k in ("FIXTURE", "REFERENCE")
    }
    inputs["MANIFEST"] = Path(str(inputs["FIXTURE"]) + ".json")
    fixture = json.loads(inputs["MANIFEST"].read_text())
    verify_model(inputs["FIXTURE"], fixture)
    if sha(inputs["FIXTURE"]) != fixture["sha256"]:
        raise ValueError("Input hash changed")
    native = native_hashes()
    hw = hardware()
    path.mkdir(parents=True, exist_ok=False)
    record = environment(hw)
    record.update(
        model=fixture["model"]["model"],
        weights=fixture["provenance"]["checkpoint_sha256"],
        inputs={k: sha(v) for k, v in inputs.items()},
        native=native,
    )
    (path / "environment.json").write_text(json.dumps(record, indent=2))
    plan = inventory()
    ordered = execution_order(plan)
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-x"]
    # Fail before all other validation if the independent reference disagrees.
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    subprocess.run([*command, OFFICIAL], check=True, env=env)
    xml = path / "results.xml"
    subprocess.run([*command, *ordered, "--junitxml", str(xml)], check=True, env=env)
    results = ET.parse(xml)
    if len(results.findall(".//testcase")) != len(plan) or results.findall(".//skipped"):
        raise ValueError("Incomplete GPU tests")
    for tool in CHECKS:
        subprocess.run(
            [
                "compute-sanitizer",
                "--tool",
                tool,
                "--error-exitcode",
                "42",
                "--log-file",
                str(path / (tool + ".log")),
                *command,
                *SUITES,
            ],
            env=env,
            check=True,
        )
    record.update(passed=True, tests=plan, sanitizers=list(CHECKS))
    (path / "qualified.json").write_text(json.dumps(record, indent=2))


def qualified(path, cfg, hw):
    proof = json.loads(path.read_text())
    if not (
        proof["passed"]
        and proof["revision"] == os.environ["NETERO_REVIEWED_SHA"]
        and proof["hardware"]["driver_version"] == hw["driver_version"]
        and proof["hardware"]["uuid"] == hw["uuid"]
        and proof["model"] == cfg["model"]
        and proof["weights"] == cfg["checkpoint"]["sha256"]
        and proof["inputs"]["FIXTURE"] == cfg["converted"]["sha256"]
        and proof["inputs"]["MANIFEST"] == cfg["model_manifest"]["sha256"]
        and proof["native"] == native_hashes()
        and proof["limits_sha256"] == sha(LIMITS)
        and proof["sanitizers"] == list(CHECKS)
    ):
        raise ValueError("Run the complete GPU suite on this revision, device, build and checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "test"))
    parser.add_argument("--out", type=Path, default=Path("build/validation"))
    args = parser.parse_args()
    if args.action == "plan":
        print(
            json.dumps(
                dict(
                    hardware="RTX PRO 6000 Blackwell x 1",
                    status="unverified",
                    models=["uma-s-1p2p1", "uma-m-1p1"],
                    tests=inventory(),
                    sanitizers=CHECKS,
                ),
                indent=2,
            )
        )
    else:
        validate(args.out)
