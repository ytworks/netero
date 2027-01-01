# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

[Round two](docs/plans/2027-01-01-uma-recovery.md) is in progress. FP32 accuracy is mandatory. The 100x target is an aspiration. TF32 is
for separate measurements only. NETUMA02 requires reconversion from the original
checkpoint and recreation of System XML. The installed package no longer needs
a development checkout.

For the previous revision 077c46a the local CPU suite passed 124 tests without skips. Both full-width synthetic
models ran full and mixed Reference MD. The [official CPU comparison](tests/uma/cpu-results.json)
covered 18 comparisons and two repeatability checks. Both SM120 wheels linked
without a GPU. The [static report](docs/sm120-resources.tsv) covers 47 kernels.
All 39 GPU tests per family were collected only. Licensed checkpoints,
production systems and current execution logs are unavailable. CUDA correctness,
memory consumption and single-trajectory speed remain unmeasured.

No GPU activity, including discovery, until the owner explicitly approves
the final revision and instructs us in chat. See [OWNER_REVIEW.md](OWNER_REVIEW.md).

## Change Log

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

### 2027-01-01 — Verify both synthetic UMA families

Recorded the [CPU measurements](tests/uma/cpu-results.json) and pinned the
reference source tree and Wigner basis to reject unreviewed changes.

### 2027-01-01 — Start the native implementation

Added a system-specific model format, C++ forward and coordinate reverse
passes, and tests under the [plugin plan](docs/plans/2027-01-01-openmm-uma.md).

### 2027-01-01 — Plan the UMA plugin

Defined the two model targets, offline validation and owner review boundary in
the [implementation plan](docs/plans/2027-01-01-openmm-uma.md).

### 2027-01-01 — Check the progress log at session start and in CI

Added the standard-library checker (`scripts/check_progress_size.py`), unit
tests (`tests/test_harness.py`), the non-blocking SessionStart hook
(`.claude/settings.json`), and the `harness` GitHub Actions workflow
(`.github/workflows/ci.yml`). This completes
[the harness plan](docs/plans/2027-01-01-development-harness.md).

### 2027-01-01 — Start the development harness

Added shared instructions (`AGENTS.md`, `CLAUDE.md`), plan conventions
(`docs/plans/README.md`), and progress log rules so contributors and coding
agents can resume work from the same
[plan](docs/plans/2027-01-01-development-harness.md).
