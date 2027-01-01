# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

[Blackwell verification and speedup](docs/plans/2027-01-01-sm120-speedup.md) is
active on one dedicated RTX PRO 6000 Blackwell (SM120, CUDA 13.4.3). Replacing
CUDA Graph conditional nodes (`maxChunks <= 16`) with a static chunk schedule
and a custom single-block 4-bit `sortEdges` kernel passed all 45 GPU tests on
UMA-S (604 s) and all 45 GPU tests on UMA-M (4368 s). Targeted Compute Sanitizer
checks passed with zero errors in `memcheck` and `synccheck`, zero netero errors
in `initcheck` (remaining uninitialized `cudaMemcpyAsync` reports originate in
external `libcupo.so.0.3` `KSpace::tune_convolution`), and zero hazards across
netero kernels in `racecheck` (`cuBLASLt` GEMM volume currently drives high
`racecheck` host RAM on multi-chunk frames).

Next: capture baseline A–D timings and `nsys` profiles on solvated `ligand`
(723 atoms, 27 ML) and `complex` (8,959 atoms, 27 ML) for UMA-S and UMA-M, then
optimize the dominant CUDA kernels while preserving strict FP32 `acceptance.json`
compliance.

All 80 stdlib unit tests pass. Licensed checkpoints and production systems remain
unavailable; all timings use synthetic full-width checkpoints.

## Change Log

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
