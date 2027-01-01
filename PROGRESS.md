# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

[Solvated examples](docs/plans/2027-01-01-solvated.md) are in progress. The
same neutral ligand will be timed in water and in a small protein complex.

[Round two](docs/plans/2027-01-01-uma-recovery.md) is implemented in
[Draft PR #2](https://github.com/ytworks/netero/pull/2) and awaits owner review.
FP32 accuracy is the acceptance criterion. TF32 is advisory. NETUMA02 and
XML v2 remain compatible with the previous revision. Each Force can reserve
up to 256 MiB of extra geometry by default in each Context.

All 147 CPU checks passed without skips. Both full-width synthetic models
ran full and mixed Reference MD. The [FAIR-Chem CPU comparisons](tests/uma/cpu-results.json)
covered 18 cases and two repeatability checks. Both SM120 wheels linked
offline. See the [kernel resource report](docs/sm120-resources.tsv).
All 45 GPU tests per model were collected only. Licensed checkpoints,
production systems and current execution logs are unavailable. CUDA correctness,
memory consumption and single-trajectory speed remain unmeasured.

No GPU activity, including discovery, until the owner explicitly approves
the final revision and instructs us in chat. See [OWNER_REVIEW.md](OWNER_REVIEW.md).

## Change Log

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
