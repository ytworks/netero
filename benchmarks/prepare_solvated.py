"""Freeze the two matched solvated examples for CPU and post-review GPU comparisons."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from examples._cli import positive_fs
from examples.solvated import CASES, DYNAMICS, EMBEDDING, FILES, load_case
from .manifest import freeze, sha


def prepare(inputs, model_dir, out, *, checkpoint="fixture.pt", converted="model.numa",
            atom_refs=None, form_refs=None, fs=DYNAMICS["fs"]):
    """Resolve model and table paths under model_dir, then validate both cases before writing."""
    inputs, model_dir, out = map(Path, (inputs, model_dir, out))
    dynamics = dict(DYNAMICS, fs=positive_fs(fs))
    tables = {k: v for k, v in (("atom_refs", atom_refs), ("form_refs", form_refs)) if v is not None}
    records = {}
    identity = None
    for case in CASES:
        folder = (inputs / case).resolve()
        topology, system, _, ml = load_case(inputs, case)
        atoms = list(topology.atoms())
        from openmm import NonbondedForce

        nb, = (f for f in system.getForces() if isinstance(f, NonbondedForce))
        current = [(atoms[i].name, atoms[i].element.symbol, nb.getParticleParameters(i)) for i in ml]
        if identity is not None and identity != current:
            raise ValueError("8W9 atom order or MM parameters differ across cases")
        identity = current
        metadata = folder / "metadata.json"
        settings = dict(
            case=case, target="representative", actual_baseline=False, checkpoint=checkpoint,
            converted=converted, inference="single_point", mm_backend="openmm", precision="mixed",
            warmup=100, steps=1000, repeats=5, report_every=0, ml_atoms=ml,
            solvated_metadata=dict(path=str(metadata), sha256=sha(metadata)),
            **dynamics, **EMBEDDING, **tables, **{key: folder / name for key, name in FILES.items()})
        records[case] = freeze(settings, model_dir)
    out.mkdir(parents=True, exist_ok=True)
    for case, record in records.items():
        (out / f"{case}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("build/solvated"))
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Base directory for relative checkpoint, converted model and table paths")
    parser.add_argument("--checkpoint", type=Path, default=Path("fixture.pt"),
                        help="Original FAIR-Chem checkpoint (default: fixture.pt)")
    parser.add_argument("--converted", type=Path, default=Path("model.numa"),
                        help="Paired NETUMA02 file (default: model.numa)")
    parser.add_argument("--atom-refs", type=Path, help="Atomic reference table used for conversion")
    parser.add_argument("--form-refs", type=Path, help="Formation reference table used for conversion")
    parser.add_argument("--fs", type=positive_fs, default=DYNAMICS["fs"],
                        help="Timestep in femtoseconds for both systems (default: %(default)s)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as empty:
        os.environ["OPENMM_PLUGIN_DIR"] = empty
        prepare(**vars(args))
