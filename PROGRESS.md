# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

[PR 2 review revisions](docs/plans/2027-01-01-uma-review.md) are in progress.
FP32 accuracy is mandatory. The 100x target is an aspiration. TF32 is for
separate measurements only. No GPU activity, including discovery, is allowed
before the owner explicitly approves the revised commit and instructs us in chat.

The following results describe the original 32e4199 submission.
Both synthetic families passed twelve comparisons against official FAIR-Chem.
The 84 local CPU tests passed without skips. Full-width fixtures ran full and
mixed Reference MD. Both SM120 wheels linked on Linux without a GPU.
The 31 GPU tests per family were collected only. Licensed checkpoints,
production systems and current execution logs remain unavailable. CUDA
correctness and single-trajectory speedup have not been measured.

## Change Log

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
