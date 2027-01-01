# netero progress

## Product

netero's product scope, architecture, and runtime environment are not decided yet.
This repository starts with a minimal development harness so contributors and
coding agents can carry context, decisions, and verification results across
sessions.

## Current Status

The [development harness](docs/plans/2027-01-01-development-harness.md) is
complete. Shared rules, plan templates, `scripts/check_progress_size.py`,
`tests/test_harness.py`, the Claude Code SessionStart hook
(`.claude/settings.json`), and [CI](.github/workflows/ci.yml) are in place.

Verified locally on Python 3.9.6: `check_progress_size.py`, 7 unit tests
(covering section order, size boundaries, entry counting, fenced examples, CLI
exit codes, and the SessionStart hook command in a shell), and `git diff --check`.
Not verified yet: a live Claude Code session startup and GitHub Actions CI run
(pending push). Product scope and runtime stack remain undecided.

## Change Log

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
