# netero

## Start here

Read [PROGRESS.md](PROGRESS.md) first, then the relevant [plan](docs/plans/).
Before a substantial change, write a [dated plan](docs/plans/README.md).
Follow the [progress log rules](.claude/rules/progress-log.md) when the plan,
decisions, verified results, or open issues change.

## Tests

- Test observable behavior. Keep each test focused on a concrete regression.
- For a bug fix, reproduce the failure in a test before changing the code.
- Keep tests deterministic. Use fixed seeds where needed and avoid pass
  criteria based on elapsed time or machine load.
- When removing a feature, remove its tests and test helpers with it.

## Before committing

Update the plan and progress log when the work changes their status. Run both
checks from the repository root with Python 3.9+ and the standard library.
Check each exit status directly rather than through a pipe.

```sh
python3 scripts/check_progress_size.py
python3 -m unittest discover -s tests -v
```

Keep commits small and focused. In the pull request, describe what changed,
what was verified, how it was verified, and anything that was not run. Check
CI and review comments after each push.
