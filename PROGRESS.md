# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

[Solvated examples](docs/solvated.md) use the same 27-atom 8W9 ligand in
water (723 atoms) and bound to 5YJ8 (8,959 atoms). Benchmark preparation
accepts paired checkpoints, optional reference tables and a timestep. New conversion
metadata identifies the role of each table. All four full-width synthetic
comparisons passed the snapshot limits again. Native Reference took
6.64 to 18.79 times as long per step as FAIR-Chem with ASE on the same core.
See the [latest measurements](benchmarks/results/solvated-review.csv).

[Round two](docs/plans/2027-01-01-uma-recovery.md) is implemented in
[Draft PR #2](https://github.com/ytworks/netero/pull/2) and awaits owner review.
FP32 accuracy is the acceptance criterion. TF32 is advisory. NETUMA02 and
XML v2 remain compatible with the previous revision. Each Force can reserve
up to 256 MiB of extra geometry by default in each Context.

All 195 CPU checks passed without skips. Both full-width synthetic models
ran full and mixed Reference MD. The [FAIR-Chem CPU comparisons](tests/uma/cpu-results.json)
covered 18 cases and two repeatability checks. Both SM120 wheels linked
offline. See the [kernel resource report](docs/sm120-resources.tsv).
All 45 GPU tests per model were collected only. Licensed checkpoints,
production systems and current execution logs are unavailable. CUDA correctness,
GPU memory consumption and GPU trajectory speed remain unmeasured.

No GPU activity, including discovery, until the owner explicitly approves
the final revision and instructs us in chat. See [OWNER_REVIEW.md](OWNER_REVIEW.md).

## Change Log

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

### 2027-01-01 — Start the second PR 2 revision

[Plan](docs/plans/2027-01-01-uma-recovery.md) for recoverable CUDA errors,
bias fallback, reporting and bounded multi-chunk geometry reuse.

### 2027-01-01 — Submit the revised UMA implementation

Replaced the interpreter with [chunked eSCN](src/core/network.h), added
per-Context MoLE specialization and conditional graphs, and split ML and MM
acceptance. Recorded CPU and SM120 checks for [PR 2](https://github.com/ytworks/netero/pull/2).

### 2027-01-01 — Start PR 2 review revisions

Adopted the [revision plan](docs/plans/2027-01-01-uma-review.md) including
NETUMA02, new XML and a chunked CUDA path before any device validation.

### 2027-01-01 — Submit the native plugin for owner review

Added CUDA kernels, OpenMM adapters, optional ytworks support and the
[comparison protocol](docs/benchmark.md). Recorded the CPU checks, build
evidence, limitations and manual GPU gate in [OWNER_REVIEW.md](OWNER_REVIEW.md).
