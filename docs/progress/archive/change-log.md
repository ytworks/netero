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
