"""Regression tests for the progress log checker and SessionStart hook."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.check_progress_size import problems_in

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_progress_size.py"
SETTINGS = ROOT / ".claude" / "settings.json"


def progress(product="", status="", changes=""):
    return (
        f"# netero progress\n## Product\n{product}"
        f"## Current Status\n{status}"
        f"## Change Log\n{changes}"
    )


class ProgressTests(unittest.TestCase):
    def test_requires_exactly_three_sections_in_order(self):
        for sections in (
            ("Product", "Change Log"),
            ("Product", "Current Status", "Current Status", "Change Log"),
            ("Current Status", "Product", "Change Log"),
            ("Product", "Current Status", "Change Log", "Notes"),
        ):
            with self.subTest(sections=sections):
                text = "".join(f"## {section}\n" for section in sections)
                self.assertTrue(problems_in(text))

    def test_section_limits_include_blank_lines_and_fenced_examples(self):
        for section, limit in (("product", 25), ("status", 80)):
            with self.subTest(section=section):
                body = "detail\n" * (limit - 4) + "\n```\n## Example\n```\n"
                self.assertEqual(problems_in(progress(**{section: body})), [])
                self.assertTrue(problems_in(progress(**{section: body + "extra\n"})))

    def test_file_limit_counts_headings_and_blank_lines(self):
        text = progress()
        text += "\n" * (200 - len(text.splitlines()))
        self.assertEqual(problems_in(text), [])
        self.assertTrue(problems_in(text + "\n"))

    def test_only_level_three_headings_in_change_log_count_as_entries(self):
        changes = "### 2027-01-01 — Update ###\n#### Details\n###not-a-heading\n" * 10
        text = progress(status="### Blockers\n", changes=changes)
        self.assertEqual(problems_in(text), [])
        self.assertTrue(problems_in(text + "  ### 2027-01-02 — Another update\n"))

    def test_fenced_headings_are_ignored_until_matching_close(self):
        for fence in ("```", "~~~", "````", "~~~~"):
            with self.subTest(fence=fence):
                shorter = fence[:-1]
                other = ("~" if fence[0] == "`" else "`") * len(fence)
                example = (
                    f"{fence}markdown\n"
                    f"{shorter}\n"
                    f"{other}\n"
                    f"{fence} still-open\n"
                    "## Example\n"
                    "### Example\n"
                    f"{fence}\n"
                )
                text = progress(
                    product="```inline``` code span\n",
                    changes="### Update\n" * 10 + example,
                )
                self.assertEqual(problems_in(text), [])
                self.assertTrue(problems_in(text + "### Another update\n"))

    def test_cli_exit_codes_for_valid_invalid_unreadable_and_missing_files(self):
        repo_run = subprocess.run(
            [sys.executable, str(CHECKER)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(repo_run.returncode, 0, repo_run.stderr)
        self.assertEqual(repo_run.stdout, "")
        self.assertEqual(repo_run.stderr, "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            valid_file = tmp_dir / "valid.md"
            valid_file.write_text(progress(changes="### 2027-01-01 — Init\n"), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(CHECKER), str(valid_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stderr, "")

            invalid_cases = {
                "too_many_entries": progress(changes="### Update\n" * 11).encode("utf-8"),
                "missing_section": b"# Progress\n## Product\n",
                "invalid_utf8": b"\xff\xfe",
            }
            for name, payload in invalid_cases.items():
                with self.subTest(case=name):
                    target = tmp_dir / f"{name}.md"
                    target.write_bytes(payload)
                    res = subprocess.run(
                        [sys.executable, str(CHECKER), str(target)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 1)
                    self.assertTrue(res.stderr.strip())

            missing = subprocess.run(
                [sys.executable, str(CHECKER), str(tmp_dir / "missing.md")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(missing.returncode, 1)
            self.assertIn("Cannot read", missing.stderr)

    def test_session_start_hook_warns_without_blocking(self):
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
        command = settings["hooks"]["SessionStart"][0]["hooks"][0]["command"]

        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "project with spaces"
            (project_dir / "scripts").mkdir(parents=True)
            shutil.copy2(CHECKER, project_dir / "scripts" / "check_progress_size.py")

            env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project_dir)}

            # Missing PROGRESS.md warns and exits 0.
            missing = subprocess.run(
                ["/bin/sh", "-c", command],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(missing.returncode, 0)
            self.assertIn("Cannot read", missing.stdout)

            # Valid PROGRESS.md is silent and exits 0.
            (project_dir / "PROGRESS.md").write_text(
                progress(changes="### 2027-01-01 — Init\n"),
                encoding="utf-8",
            )
            valid = subprocess.run(
                ["/bin/sh", "-c", command],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(valid.returncode, 0)
            self.assertEqual(valid.stdout, "")

            # Invalid PROGRESS.md warns and still exits 0.
            (project_dir / "PROGRESS.md").write_text(
                progress(changes="### Update\n" * 11),
                encoding="utf-8",
            )
            invalid = subprocess.run(
                ["/bin/sh", "-c", command],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(invalid.returncode, 0)
            self.assertIn("11 Change Log entries", invalid.stdout)

            # Fallback works when CLAUDE_PROJECT_DIR is unset and cwd is the repo root.
            env_without_dir = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
            fallback = subprocess.run(
                ["/bin/sh", "-c", command],
                cwd=project_dir,
                env=env_without_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fallback.returncode, 0)
            self.assertIn("11 Change Log entries", fallback.stdout)
