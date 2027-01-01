"""Check the post-approval test order against the audited catalog without a GPU."""

import json
from pathlib import Path
import unittest

from benchmarks import validation


class ValidationOrderTests(unittest.TestCase):
    def setUp(self):
        catalog = Path(__file__).resolve().parents[1] / "docs/gpu-plan.json"
        self.plan = json.loads(catalog.read_text())["tests"]
        self.ids = [row["id"] for row in self.plan]
        prefix = "tests/gpu/test_native_gpu.py::"
        self.official = prefix + "test_official_ef"
        self.graph = [prefix + f"test_chunk_boundary[{k}]" for k in (512, 1024, 2048, 4096)]
        self.graph.append(prefix + "test_multichunk_geometry")

    def test_nested_graph_checks_follow_the_official_preflight(self):
        ordered = validation.execution_order(self.plan)
        self.assertEqual(ordered[:5], self.graph)
        self.assertEqual(ordered[5:], [node for node in self.ids if node not in self.graph])
        self.assertCountEqual(ordered, self.ids)

    def test_missing_priority_case_cannot_be_hidden_by_unchanged_total(self):
        for missing in [self.official, *self.graph]:
            with self.subTest(missing=missing):
                altered = [dict(row, id=row["id"] + "_renamed") if row["id"] == missing else row
                           for row in self.plan]
                with self.assertRaisesRegex(ValueError, "priority"):
                    validation.execution_order(altered)
