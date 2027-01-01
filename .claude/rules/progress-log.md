# Progress log

Keep [PROGRESS.md](../../PROGRESS.md) in English. Update it when a plan starts,
finishes, or is dropped, a significant decision or result changes, or a blocker
appears or clears. Skip routine edits.

Use exactly these three level-two headings in order. Keep the file within
200 lines, counting headings, blank lines, and fenced examples. Section line
limits exclude the heading itself.

- `## Product` — Up to 25 lines of agreed goals and open decisions.
- `## Current Status` — Up to 80 lines. Replace this snapshot in place as work
  progresses. Record what works, what was verified, what remains untested, and
  any blockers. Keep it consistent with the `Status:` lines in `docs/plans/`.
- `## Change Log` — Up to 10 entries, newest first. Start each entry with
  `### YYYY-MM-DD — short title`. Summarize what changed and why, and link to
  the plan, PR, or repository path that will still make sense in the archive.

Never rewrite or delete past Change Log entries; add a new entry to correct an
earlier one. When the log exceeds its budget, keep the five newest entries and
prepend the older entries verbatim, in order, to
`docs/progress/archive/change-log.md` (create it on first use). Shorten the
snapshots if needed, and archive in its own commit before other work touches
`PROGRESS.md`.

Run `python3 scripts/check_progress_size.py` to check the headings and limits.
Claude Code warns at session start. CI fails on violations.
