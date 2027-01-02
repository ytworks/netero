#!/usr/bin/env bash
# Short, single-trajectory Linux CPU comparison. Keep both paths on one host.
set -euo pipefail
python=$1
build=$2
models=$3
cases=$4
export OPENMM_PLUGIN_DIR="$build/empty" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OPENMM_PLUGIN_DIR"
[[ -n "$models" && -n "$cases" && -z "$(ls -A "$OPENMM_PLUGIN_DIR")" ]] || exit 2
for model in $models; do
    case "$model" in uma-s-1p2p1|uma-m-1p1) ;; *) exit 2 ;; esac
    dir="$build/solvated-models/$model"
    for input in $cases; do
        case "$input" in ligand|complex) ;; *) exit 2 ;; esac
        dst="$build/solvated-results/$model/$input"
        if [[ -e "$dst" ]]; then
            echo "Already exists: $dst. Use a fresh BUILD directory." >&2
            exit 2
        fi
    done
    mkdir -p "$dir"
    "$python" -m tools.uma.checkpoint --model "$model" --out "$dir/fixture.pt"
    sha=$(sha256sum "$dir/fixture.pt" | cut -d' ' -f1)
    "$python" -m tools.uma.convert --model "$model" --checkpoint "$dir/fixture.pt" \
        --sha256 "$sha" --out "$dir/model.numa"
    "$python" -m benchmarks.prepare_solvated --inputs "$build/solvated" --model-dir "$dir" --out "$dir"
    for input in $cases; do
        "$python" -u -m benchmarks.solvated_cpu --manifest "$dir/$input.json" \
            --out "$build/solvated-results/$model/$input"
    done
done
