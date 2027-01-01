# netero progress

## Product

netero targets native UMA-S and UMA-M inference for OpenMM, including optional
ytworks/cuPotential integration. The target is a 100x speedup per single
trajectory at matching precision and MD conditions, separately for each model.

## Current Status

The [native plugin plan](docs/plans/2027-01-01-openmm-uma.md) is in progress. The
development harness passes its seven tests. Production inputs, reference runs
and licensed checkpoints have not been identified. No GPU activity is allowed
until the owner explicitly clears the reviewed revision in the chat.

The first native CPU build passed five focused tests on deterministic small
fixtures for both degrees. This covers finite differences, symmetry, cell lists
and invalid input. Full-width fixtures ran on CPU. The first official comparison workflow failed
at ASE calculator setup. The correction awaits a rerun. The macOS wheel passed
ten Reference tests for each small fixture. The SM120 kernels and the pinned
ytworks integration are ready for offline compilation, with no GPU validation.
See [PR 2](https://github.com/ytworks/netero/pull/2).

## Change Log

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
