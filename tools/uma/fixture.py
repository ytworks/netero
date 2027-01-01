"""Create reproducible, nonphysical test weights without a model download."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .lower import MEDIUM, SHAPES, SMALL, TASKS, Weights, write_model


class RandomWeights(Weights):
    """Generate one parameter at a time, independent of traversal or selected system."""

    def __init__(self, seed):
        super().__init__({})
        self.seed = seed

    def read(self, name, shape):
        seed = hashlib.sha256(f"netero/{self.seed}/{name}".encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed[:16], "little")))
        x = rng.random(shape, dtype=np.float32)
        x -= 0.5
        if name.endswith("affine_weight") or (len(shape) == 1 and name.endswith(".weight")):
            x *= 0.1
            x += 1
            return x
        if "embedding" in name and "rad_func" not in name:
            x *= 0.3
        elif name.endswith("bias"):
            x *= 0.06
        else:
            x *= 2 / np.sqrt(shape[-1])
        return x


def fixture(out, model, tiny=False, seed=41):
    shape = SHAPES[model]
    if tiny:
        shape = replace(shape, channels=8, experts=4, basis=8)
    refs = {z: 0.1*z for z in range(1, 100)}
    tables = {name: dict(rmsd=float(np.float32(1.342)), normalizer_mean=0., element_refs=refs,
                         isolated=[(z, 101, v) for z, v in refs.items()] if model == MEDIUM else [])
              for name in TASKS[model]}
    provenance = dict(kind="tiny" if tiny else "synthetic", seed=seed, physical=False,
                      checkpoint_sha256=None, reference_tables={})
    return write_model(out, shape, RandomWeights(seed), tables, provenance)


def add_model_args(parser):
    parser.add_argument("--model", choices=SHAPES, default=SMALL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tiny", action="store_true", help="reduced channel/expert counts for smoke tests only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    manifest = fixture(args.out, args.model, args.tiny, args.seed)
    print(manifest["sha256"], args.out)


if __name__ == "__main__":
    main()
