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
