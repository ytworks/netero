#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_HOME:?provide the verified 13.4.3 toolkit}"
: "${CUTLASS_ROOT:?provide the pinned CUTLASS checkout}"
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
export PATH="$CUDA_HOME/bin:$PATH"
export OPENMM_PLUGIN_DIR="$(mktemp -d)"
trap 'rmdir "$OPENMM_PLUGIN_DIR"' EXIT
export CMAKE_ARGS="-DNETERO_CUDA=ON -DCUDAToolkit_ROOT=$CUDA_HOME"
export CMAKE_BUILD_PARALLEL_LEVEL=2
mkdir -p build/offline
python -m tools.dependencies offline > build/offline/dependencies.json
python -c 'import json,sys; assert json.load(open(sys.argv[1]))["cuda"]["version"] == "13.4.3", "Use CUDA 13.4.3"' "$CUDA_HOME/version.json"
# Capture nvcc's ptxas reports for every entry function in this exact wheel.
python -m pip wheel --verbose --no-cache-dir --no-build-isolation --no-deps --no-index . \
    -w build/offline 2>&1 | tee build/offline/compiler.log
python -m zipfile -e build/offline/openmm_uma-*.whl build/offline/unpacked
lib=build/offline/unpacked/openmm_uma/libOpenMMUmaCUDA.so
readelf -d "$lib"
cuobjdump --list-elf "$lib" > build/offline/cubins.txt
grep -q sm_120 build/offline/cubins.txt
cuobjdump --dump-resource-usage --gpu-architecture sm_120 "$lib" > build/offline/resources.txt
python -m tools.resources build/offline
sha256sum build/offline/*.whl "$lib"
python -m tools.artifact build/offline/openmm_uma-*.whl build/offline/provenance.json
cat build/offline/provenance.json
