#!/usr/bin/env python3
"""Check the layout and size limits of PROGRESS.md against .claude/rules/progress-log.md."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROGRESS = Path(__file__).resolve().parents[1] / "PROGRESS.md"
SECTIONS = ["Product", "Current Status", "Change Log"]
SECTION_LIMITS = {"Product": 25, "Current Status": 80}
MAX_LINES = 200
MAX_ENTRIES = 10

FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
HEADING_RE = re.compile(r" {0,3}(#{2,3})(?:[ \t]+(.*))?")
CLOSING_HASHES_RE = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")


def mask_code_blocks(lines: list[str]):
    """Replace fenced code blocks with empty strings so they count toward line limits only."""
    fence = ""
    for line in lines:
        marker = FENCE_RE.fullmatch(line)
        if fence:
            if marker and marker.group(1).startswith(fence) and not marker.group(2).strip(" \t"):
                fence = ""
        elif marker and (marker.group(1)[0] == "~" or "`" not in marker.group(2)):
            fence = marker.group(1)
        else:
            yield line
            continue
        yield ""


def parse_heading(line: str) -> tuple[str, str] | None:
    """Return (hashes, title) for an ATX level-2 or level-3 heading, or None."""
    match = HEADING_RE.fullmatch(line)
    if not match:
        return None
    title = (match.group(2) or "").strip()
    title = CLOSING_HASHES_RE.sub("", title).strip()
    return match.group(1), title


def problems_in(text: str) -> list[str]:
    """Return rule violations in PROGRESS.md text (empty list means valid)."""
    lines = text.splitlines()
    sections: list[str] = []
    sizes = dict.fromkeys(SECTION_LIMITS, 0)
    entries = 0
    current: str | None = None

    for line in mask_code_blocks(lines):
        heading = parse_heading(line)
        if heading and heading[0] == "##":
            current = heading[1]
            sections.append(current)
        elif current in sizes:
            sizes[current] += 1
        elif current == "Change Log" and heading:
            entries += 1

    problems: list[str] = []
    if sections != SECTIONS:
        problems.append(f"expected sections {SECTIONS}, found {sections}")
    if len(lines) > MAX_LINES:
        problems.append(f"{len(lines)} lines (limit {MAX_LINES})")
    for section, limit in SECTION_LIMITS.items():
        if sizes[section] > limit:
            problems.append(f"{section} has {sizes[section]} lines (limit {limit})")
    if entries > MAX_ENTRIES:
        problems.append(f"{entries} Change Log entries (limit {MAX_ENTRIES})")
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) > 1:
        print("Usage: check_progress_size.py [path]", file=sys.stderr)
        return 2
    path = Path(args[0]) if args else PROGRESS
    try:
        problems = problems_in(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as error:
        print(f"Cannot read {path}: {error}", file=sys.stderr)
        return 1
    if problems:
        for problem in problems:
            print(f"PROGRESS.md: {problem}", file=sys.stderr)
        print("See .claude/rules/progress-log.md for limits and archiving.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
