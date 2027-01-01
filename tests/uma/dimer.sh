#!/usr/bin/env bash
# Generate the paired CPU artifacts for examples/water.pdb residues 1 and 3.
set -euo pipefail
model=$1
work=$2
mkdir -p "$work"
python -m tools.uma.checkpoint --model "$model" --out "$work/fixture.pt"
sha=$(sha256sum "$work/fixture.pt" | cut -d' ' -f1)
args=(--checkpoint "$work/fixture.pt" --sha256 "$sha")
python -m tools.uma.convert --model "$model" "${args[@]}" --z 8,1,1,8,1,1 --out "$work/dimer.numa"
python -m tools.uma.reference "${args[@]}" --system tests/uma/dimer.json --out "$work/dimer.npz"
python -m tools.uma.compare --model "$work/dimer.numa" --reference "$work/dimer.npz"
