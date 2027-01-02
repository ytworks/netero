"""Freeze two independent hashes for inputs and the actual converted weights."""

import argparse
import hashlib
import json
from pathlib import Path

from tools.uma import SOURCE, check_reference_roles, reference_table_roles


def sha(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)
        return digest.hexdigest()


def identity(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_model(path, details):
    """Match the on-disk model ID, FAIR-Chem revision and checkpoint to the JSON."""
    if details["source"] != SOURCE:
        raise ValueError("Unexpected FAIR-Chem source")
    checkpoint = details["provenance"].get("checkpoint_sha256")
    if not checkpoint:
        raise ValueError("A benchmark needs a paired FAIR-Chem checkpoint")
    with Path(path).open("rb") as artifact:
        if artifact.read(8) != b"NETUMA02" or details.get("format") != "NETUMA02":
            raise ValueError("Expected NETUMA02. Reconvert the original model.")
        for field in (details["model"]["model"], SOURCE, checkpoint):
            encoded = field.encode("ascii")
            if (artifact.read(4) != len(encoded).to_bytes(4, "little") or
                    artifact.read(len(encoded)) != encoded):
                raise ValueError("NETUMA02 header disagrees with sidecar metadata")


def freeze(settings, base=Path(".")):
    config = dict(settings)
    for k in (
        "checkpoint",
        "converted",
        "structure",
        "mm_xml",
        "positions",
        "atom_refs",
        "form_refs",
        "source_log",
        "legacy_result",
    ):
        if config.get(k):
            path = (base / config[k]).resolve(strict=True)
            config[k] = dict(path=str(path), sha256=sha(path))
    if not config.get("structure"):
        config["example_pdb"] = dict(
            path=str(Path("examples/water.pdb").resolve()), sha256=sha("examples/water.pdb")
        )
    manifest = Path(config["converted"]["path"] + ".json")
    details = json.loads(manifest.read_text())
    verify_model(config["converted"]["path"], details)
    if "system" in details or "system" in config:
        raise ValueError("Supply task, charge and spin in the benchmark settings")
    if config.get("task") not in details["tasks"]:
        raise ValueError("Unknown model task")
    for name, low in (("charge", -100), ("spin", 0)):
        if type(config.get(name)) is not int or not low <= config[name] <= 100:
            raise ValueError("Invalid benchmark " + name)
    atoms = config["ml_atoms"]
    if (not isinstance(atoms, list) or any(type(i) is not int or i < 0 for i in atoms)
            or len(set(atoms)) != len(atoms)):
        raise ValueError("Invalid ML particle selection")
    if atoms and type(config.get("mlLongRange")) is not bool:
        raise ValueError("Use an explicit mlLongRange flag")
    config["model_manifest"] = dict(path=str(manifest), sha256=sha(manifest))
    if config["converted"]["sha256"] != details["sha256"]:
        raise ValueError("Converted artifact hash mismatch")
    if config["checkpoint"]["sha256"] != details["provenance"].get("checkpoint_sha256"):
        raise ValueError("Baseline and native weights differ")
    config.update(
        model=details["model"]["model"],
        real_weights=details["provenance"]["kind"] == "checkpoint",
        source=details["source"],
    )
    # Match the filename used at conversion, including for symlinks to cached blobs.
    roles = reference_table_roles(settings.get("atom_refs"), settings.get("form_refs"))
    tables = {name: config[key]["sha256"] for key, name in roles.items()}
    if tables != details["provenance"].get("reference_tables", {}):
        raise ValueError("Reference tables differ")
    check_reference_roles(details["provenance"], roles)
    if config.get("integrator_backend", "openmm") not in ("openmm", "cupotential"):
        raise ValueError("Unknown baseline integrator")
    if config.get("ml_atoms") and config["precision"] == "double":
        raise ValueError("C and D require single or mixed OpenMM precision")
    if not config.get("ml_atoms") and config["mm_backend"] != "openmm":
        raise ValueError("All-UMA systems have no MM backend to replace")
    if config.get("legacy_result"):
        previous = json.loads(Path(config["legacy_result"]["path"]).read_text())
        if (
            previous["openmm"] == "8.6.1"
            or previous["checkpoint_sha256"] != config["checkpoint"]["sha256"]
            or not previous["ms_step"] > 0
        ):
            raise ValueError("Invalid older OpenMM comparison")
        config["actual_baseline"] = False
    if config["mm_backend"] not in ("openmm", "cupotential"):
        raise ValueError("unknown baseline MM backend")
    if config["model"] not in ("uma-s-1p2p1", "uma-m-1p1"):
        raise ValueError("Unknown checkpoint")
    if config["target"] not in ("representative", "production"):
        raise ValueError("Unknown target")
    if config["target"] == "production" and not (
        config.get("source_log")
        and config.get("structure")
        and config["real_weights"]
        and config.get("actual_baseline")
    ):
        raise ValueError("Production needs actual inputs, real weights and the original execution log")
    if config.get("ml_atoms") and config.get("structure") and not config.get("mm_xml"):
        raise ValueError("Provide the original unsplit MM System XML")
    if (
        config["precision"] not in ("single", "mixed", "double")
        or config["inference"] != "single_point"
    ):
        raise ValueError("Expected explicit FP32 UMA and a supported OpenMM precision")
    if config["warmup"] < 100 or config["steps"] < 1000 or config["repeats"] < 5:
        if not config.get("short_reason"):
            raise ValueError("Record the reason for a shortened run")
    if min(config[k] for k in ("warmup", "steps", "repeats", "fs")) <= 0:
        raise ValueError("Invalid integration conditions")
    return dict(settings=config, conditions=identity(config))


def load(path):
    record = json.loads(Path(path).read_text())
    cfg = record["settings"]
    if cfg["source"] != SOURCE:
        raise ValueError("Unexpected FAIR-Chem source")
    if identity(cfg) != record["conditions"]:
        raise ValueError("Conditions changed after freeze")
    for obj in cfg.values():
        if isinstance(obj, dict) and "path" in obj and sha(obj["path"]) != obj["sha256"]:
            raise ValueError("File changed after freeze")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = freeze(json.loads(args.settings.read_text()), args.settings.parent)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
