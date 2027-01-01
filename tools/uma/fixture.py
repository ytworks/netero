"""Create reproducible, nonphysical test weights without a model download."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .lower import Program, SHAPES, SMALL, System, Weights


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
        if name.endswith(("affine_weight", ".1.weight", ".4.weight")) and len(shape) <= 2 and shape[-1] != 1:
            if "affine_weight" in name or len(shape) == 1:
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


def fixture(out, model, system, tiny=False, seed=41):
    shape = SHAPES[model]
    if tiny:
        shape = replace(shape, channels=8, experts=4, basis=8)
    program = Program(shape, system, RandomWeights(seed)).build()
    refs = [0.1*z for z in system.z]
    return program.write(out, float(np.float32(1.342)), sum(refs),
                         dict(kind="tiny" if tiny else "synthetic", seed=seed,
                              element_refs=refs, physical=False))


def add_system_args(parser):
    parser.add_argument("--model", choices=SHAPES, default=SMALL)
    parser.add_argument("--z", type=lambda z: tuple(map(int, z.split(","))), required=True,
                        help="ordered atomic numbers, including link atoms, comma-separated")
    parser.add_argument("--task", default="omol")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int)
    parser.add_argument("--out", type=Path, required=True)


def system_args(args):
    spin = int(args.task == "omol") if args.spin is None else args.spin
    return System(args.z, args.task, args.charge, spin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_system_args(parser)
    parser.add_argument("--tiny", action="store_true", help="reduced channel/expert counts for smoke tests only")
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    manifest = fixture(args.out, args.model, system_args(args), args.tiny, args.seed)
    print(manifest["sha256"], args.out)


if __name__ == "__main__":
    main()
