#!/usr/bin/env bash
set -euo pipefail
model=$1
size=$2
work=$3
mkdir -p "$work"
opts=()
case "$size" in
  tiny) opts+=(--tiny) ;;
  full) ;;
  *) echo "expected tiny or full" >&2; exit 2 ;;
esac
python -m tools.uma.checkpoint --model "$model" "${opts[@]}" --out "$work/test.pt"
sha=$(sha256sum "$work/test.pt" | cut -d' ' -f1)
ckpt=(--checkpoint "$work/test.pt" --sha256 "$sha")
python -m tools.uma.convert --model "$model" "${opts[@]}" "${ckpt[@]}" --z 8,1,1 --out "$work/test.numa"
for frame in water triclinic; do
  python -m tools.uma.reference "${ckpt[@]}" --system "tests/uma/$frame.json" --out "$work/$frame.npz"
  python -m tools.uma.compare --model "$work/test.numa" --reference "$work/$frame.npz"
done
if [[ "$size" == tiny ]]; then
  python -m tools.uma.reference "${ckpt[@]}" --system tests/uma/water.json --fp64 --out "$work/fp64.npz"
  python -m tools.uma.compare --model "$work/test.numa" --reference "$work/fp64.npz"
  python -m tools.uma.reference "${ckpt[@]}" --system tests/uma/water.json --seed 43 --out "$work/repeat.npz"
  python -m tools.uma.repeatability "$work/water.npz" "$work/repeat.npz" "$work/fp64.npz"
else
  python -m tools.uma.convert --model "$model" "${ckpt[@]}" --z 8,1,1,8,1,1 --out "$work/dimer.numa"
  python -m tools.uma.reference "${ckpt[@]}" --system tests/uma/dimer.json --out "$work/dimer.npz"
  python -m tools.uma.compare --model "$work/dimer.numa" --reference "$work/dimer.npz"
fi
