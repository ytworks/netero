"""Black-box tests of the standalone C++ executable. No OpenMM or torch import."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.uma.fixture import fixture
from tools.uma.lower import SMALL, MEDIUM, System


XYZ = np.array([[0., 0., 0.], [1., .05, -.06], [.1, .9, -.2]])
CLI = os.environ.get("NETERO_EVAL", "build/core/tests/native/uma_eval")


def evaluate(model, frames, search="pairs", z="8,1,1"):
    lines = [" ".join(map(str, frame.flatten())) for frame in frames]
    p = subprocess.run([CLI, model, z, "omol", "0", "1"], input="\n".join(lines),
                       text=True, capture_output=True,
                       env=dict(os.environ, NETERO_CHECK_ENERGY="1", NETERO_SEARCH=search))
    if p.returncode:
        raise ValueError(p.stderr)
    rows = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(rows) == len(lines)
    return rows


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.models = [Path(cls.temp.name) / m for m in (SMALL, MEDIUM)]
        for file in cls.models:
            fixture(file, file.name, System((8, 1, 1), "omol", 0, 1), tiny=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_checkpointed_adjoint(self):
        for m in self.models:
            frames = [XYZ, XYZ*1.4, XYZ*9]
            with patch.dict(os.environ, NETERO_RECOMPUTE="0"):
                stored = evaluate(m, frames)
            with patch.dict(os.environ, NETERO_RECOMPUTE="1"):
                self.assertEqual(evaluate(m, frames), stored)

    def test_directional_derivative(self):
        direction = np.random.default_rng(19).normal(size=(3, 3))
        direction /= np.linalg.norm(direction)
        for model in self.models:
            for h in (0.01, 0.004, 0.002):
                base, plus, minus = evaluate(model, [XYZ, XYZ+h*direction, XYZ-h*direction])
                fd = (minus["energy"]-plus["energy"])/(2*h)
                self.assertAlmostEqual(fd, np.dot(base["forces"], direction.ravel()), delta=0.0004)

    def test_symmetries(self):
        q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
        for model in self.models:
            a, b, c = evaluate(model, [XYZ, XYZ@q+1., XYZ[[0, 2, 1]]])
            f = np.reshape(a["forces"], (3, 3))
            np.testing.assert_allclose(f.sum(0), 0, atol=3e-6)
            for result, expected in [(b, f@q), (c, f[[0, 2, 1]])]:
                self.assertAlmostEqual(a["energy"], result["energy"], delta=5e-6)
                np.testing.assert_allclose(result["forces"], expected.ravel(), atol=1.5e-5)

    def test_skin_cell_and_multi_image(self):
        box = np.array([[5., 0, 0], [1., 5., 0], [0., 1., 5.]])
        frames = [np.vstack((r, b)) for r, b in [(XYZ, box), (XYZ+.05, box),
                   (XYZ+box[0], box), (XYZ, box*3), (XYZ, box)]]
        for model in self.models:
            grid = evaluate(model, frames, "cells")
            all_pairs = evaluate(model, frames)
            self.assertEqual(grid, all_pairs)
            self.assertEqual([f["rebuilds"] for f in grid], [1, 1, 2, 3, 4])
            self.assertGreater(grid[0]["edges"], 6)
            self.assertEqual(grid[3]["edges"], 6)
            self.assertEqual(grid[0]["forces"], grid[-1]["forces"])

    def test_cutoff_enter_exit(self):
        frames = [np.array([[0., 0, 0], [x, 0, 0], [15., 0, 0]]) for x in (6.1, 5.9, 6.01)]
        for m in self.models:
            values = evaluate(m, frames)
            self.assertEqual([v["edges"] for v in values], [0, 2, 0])
            self.assertEqual([v["rebuilds"] for v in values], [1, 1, 1])
            self.assertEqual(values[0]["forces"], [0]*9)

    def test_isolated_energy_and_periodic_images(self):
        m = Path(self.temp.name) / "single"
        fixture(m, MEDIUM, System((8,), "omol", 0, 1), tiny=True)
        isolated, periodic, restored = evaluate(m, [
            np.zeros(3), np.r_[np.zeros(3), 5.*np.eye(3).ravel()], np.zeros(3)], z="8")
        self.assertAlmostEqual(isolated["energy"], 0.8)
        self.assertEqual(isolated["forces"], [0]*3)
        self.assertEqual(periodic["edges"], 6)
        self.assertEqual(restored["edges"], 0)

    def test_degenerate_shell_is_not_truncated(self):
        # A single-atom cubic crystal has degenerate high coordination shells.
        m = Path(self.temp.name) / "shell"
        fixture(m, SMALL, System((6,), "omol", 0, 1), tiny=True)
        row, = evaluate(m, [np.r_[np.zeros(3), 1.1*np.eye(3).ravel()]], z="6")
        d2 = np.sum((np.indices((13,13,13))-6)**2,axis=0).ravel()
        d2 = sorted(d for d in d2 if d and d*1.21<=36)
        expected = sum(d<=d2[300] for d in d2)
        self.assertGreater(expected,300)
        self.assertEqual(row["edges"],expected)

    def test_invalid_inputs(self):
        m = self.models[0]
        with self.assertRaisesRegex(ValueError, "order"):
            evaluate(m, [XYZ], z="1,8,1")
        with self.assertRaisesRegex(ValueError, "singular"):
            evaluate(m, [np.vstack((XYZ, np.zeros((3, 3))))])
        bad = m.with_suffix(".broken")
        bad.write_bytes(m.read_bytes()[:-16])
        with self.assertRaisesRegex(ValueError, "weight count"):
            evaluate(bad, [XYZ])
