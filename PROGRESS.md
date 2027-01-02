# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

[Blackwell verification and speedup](docs/plans/2027-01-01-sm120-speedup.md) is
complete on RTX PRO 6000 Blackwell (SM120, CUDA 13.4.3). Commit `af304ef` builds
with 0 register spills across all 100 SM120 kernels ([sm120-resources.tsv](docs/sm120-resources.tsv))
and passes all 45 GPU tests on UMA-S (579 s) and all 45 GPU tests on UMA-M
(4,486 s). Compute Sanitizer on `test_native_gpu.py` (including Ozaki INT8
Tensor Core GEMMs, batched `radialMLP`, and `chunk_boundary[512]`) passes with
0 `memcheck` errors, 0 unfiltered `initcheck` errors, 0 `synccheck` (`kns=netero`)
errors, and 0 `racecheck` (`kns=netero`) hazards. Remaining external tool limits:
prebuilt `libcupo.so.0.3` reports uninitialized `cudaMemcpyAsync` inside
`KSpace::tune_convolution` under `initcheck`, and unfiltered `synccheck` overflows
CUDA 13.4.3's barrier tracker inside NVIDIA's `nvjet` TMA kernels.

Paired strict-FP32 medians (5×1000 steps native, 3×100 steps PyTorch A, 0 host
syncs, all passing `acceptance.json`): UMA-S `ligand` B **1.221 ms/step**
(7.07 ns/day, **55.6× vs A**, **3.76× vs baseline**), UMA-S `complex` D
**1.271 ms/step** (6.80 ns/day, **54.7× vs A**, **3.65× vs baseline**), UMA-M
`ligand` B **5.539 ms/step** (1.56 ns/day, **26.6× vs A**, **3.84× vs baseline**),
UMA-M `complex` D **5.639 ms/step** (1.53 ns/day, **27.4× vs A**, **3.77× vs
baseline**). GEMM + stream overlap now represents ~81% of UMA-M step time.

All 80 stdlib unit tests pass. Licensed checkpoints and production systems remain
unavailable; all timings use synthetic full-width checkpoints.

## Change Log

### 2027-01-02 — Complete SM120 optimization (3.7–3.8x native speedup) and full GPU qualification

Completed [the SM120 speedup plan](docs/plans/2027-01-01-sm120-speedup.md): fused
SO(2) complex GEMMs (9->3/conv) with 3-stream graph execution, bounded single-chunk
activation caching, autotuned exact-FP32 Ozaki 3M×3N INT8 Tensor Core GEMMs,
all-layer batched `radialMLP` overlapped with geometry prep, vectorized `float4`
edge/node kernels, and async `GatherGrad + radial.last(bwd)` overlap across
`spectral(bwd)`. Verified 45/45 UMA-S and 45/45 UMA-M GPU tests, 0 spills across
100 SM120 kernels, clean Compute Sanitizer checks, and 5×1000-step paired A–D
medians (UMA-S 54.7–55.6× vs A; UMA-M 26.6–27.4× vs A) within `acceptance.json`.

### 2027-01-01 — Pass all 45 GPU tests on UMA-S and UMA-M with static graphs

Replaced conditional graph subgraphs (`maxChunks <= 16`) and CUB radix sort
with a static chunk schedule and a 1-block 4-bit `sortEdges` kernel in
[the SM120 speedup plan](docs/plans/2027-01-01-sm120-speedup.md). Both UMA-S
and UMA-M passed all 45 GPU tests on RTX PRO 6000 Blackwell with zero
`memcheck`/`synccheck` errors and zero netero `racecheck`/`initcheck` findings.
### 2027-01-01 — Preserve stock LJPME dispersion

Completed the [repair](docs/plans/2027-01-01-device-ljpme.md) and checked
the split on Reference. Separated the CUDA 13.4.3 validation dependencies
from the PyTorch benchmark environment. Both sets of native hashes matched.
The revised code has only been tested on CPU and built offline.

### 2027-01-01 — Start device checks and investigate LJPME

Recorded an energy discrepancy in the automatic LJPME comparison. The
[repair plan](docs/plans/2027-01-01-device-ljpme.md) keeps the original
reference and tolerances.

### 2027-01-01 — Complete the solvated example revisions

Implemented the [review plan](docs/plans/2027-01-01-solvated-review.md).
Both examples now share runtime options and update virtual sites. Rechecked
all four CPU pairs with unchanged input hashes. After approval, the official
comparison will precede the chunk boundary and multi-chunk graph checks.

### 2027-01-01 — Start the solvated example review

Plan [checkpoint and timestep options](docs/plans/2027-01-01-solvated-review.md) for
both solvated cases and prioritize the nested graph checks after approval.

### 2027-01-01 — Measure solvated 8W9 on CPU

Completed the [solvated plan](docs/plans/2027-01-01-solvated.md). Repeated all
four cases after an interrupted run and removed the benchmark callback's
unnecessary model serialization. Saved [measurements](benchmarks/results/solvated-cpu.json)
and kept GPU comparisons behind explicit owner approval.

### 2027-01-01 — Plan two matched solvated examples

Use the 60-residue 5YJ8 structure for a short [CPU comparison](docs/plans/2027-01-01-solvated.md)
of both UMA families and reuse the inputs for the manual performance suite.

### 2027-01-01 — Submit the second PR 2 revision

[Review record](OWNER_REVIEW.md) covers the cuBLASLt bias retry, cumulative
plan counts, recoverable faults, bounded geometry reuse and empty-row handling.
Added CPU regressions for grid conversion and allocation failures.
