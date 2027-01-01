"""Black-box tests of the standalone C++ executable. No OpenMM or torch import."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


import numpy as np

from tools.uma.fixture import fixture
from tools.uma.lower import SMALL, MEDIUM


XYZ = np.array([[0., 0., 0.], [1., .05, -.06], [.1, .9, -.2]])
CLI = os.environ.get("NETERO_EVAL", "build/core/tests/native/uma_eval")


def evaluate(model, frames, search="pairs", z="8,1,1", chunk=4096, task="omol", charge=0, spin=1,
             recompute=False, cache=None):
    lines = [" ".join(map(str, frame.flatten())) for frame in frames]
    p = subprocess.run([CLI, model, z, task,str(charge),str(spin)], input="\n".join(lines),
                       text=True, capture_output=True,
                       env=dict(os.environ, **({"NETERO_TEST_CACHE": str(cache)} if cache is not None else {}), NETERO_CHECK_ENERGY="1", NETERO_SEARCH=search,
                                NETERO_RECOMPUTE=str(int(recompute)), NETERO_TEST_CHUNK=str(chunk)))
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
            fixture(file, file.name, tiny=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_same_file_for_different_systems(self):
        for model in self.models:
            base, = evaluate(model,[XYZ])
            order = [1,0,2]
            swapped, = evaluate(model,[XYZ[order]],z="1,8,1")
            self.assertAlmostEqual(base["energy"],swapped["energy"],delta=5e-6)
            np.testing.assert_allclose(np.reshape(base["forces"],(-1,3))[order].ravel(),
                                       swapped["forces"],atol=1.5e-5)
            for opts in [dict(z="6,1,1"),dict(charge=1),dict(spin=3),dict(task="omat",spin=0)]:
                other, = evaluate(model,[XYZ],**opts)
                self.assertNotEqual(base["energy"],other["energy"])
            self.assertEqual(evaluate(model,[XYZ])[0],base)

    def test_exact_windows_including_asymmetric_graphs(self):
        for width in (512,1024,2048,4096):
            for n in (0,1,width-1,width,width+1,2*width+1):
                lines = subprocess.check_output([CLI, "--windows", str(n), str(width)], text=True)
                self.assertEqual([tuple(map(int,line.split())) for line in lines.splitlines()],
                                 [(i,min(width,n-i)) for i in range(0,n,width)])

    def test_chunk_boundaries(self):
        for model in self.models:
            # All 65 particles lie within the cutoff, giving 4160 directed edges.
            x = np.random.default_rng(90).uniform(0,2,(65,3))
            z = ",".join(["8"]*len(x))
            base, = evaluate(model,[x],z=z)
            self.assertEqual(base["edges"],4160)
            for size in (512,1024,2048):
                result, = evaluate(model,[x],z=z,chunk=size)
                self.assertAlmostEqual(base["energy"], result["energy"],delta=1e-4)
                np.testing.assert_allclose(result["forces"],base["forces"],atol=2e-4)

    def test_partial_cache_and_overflow(self):
        # 51*50 = 2550 active edges spanning five 512-row chunks.
        x = np.random.default_rng(72).uniform(0,2,(51,3))
        z = ",".join(["8"]*len(x))
        frames = [x, x*1.04]
        for model,passes,stored in zip(self.models,(10,22),(3,1)):
            fresh = evaluate(model, frames, z=z, chunk=512, recompute=True,cache=256)
            for cap,keep in [(0,0),(1,stored),(256,5)]:
                cached = evaluate(model,frames,z=z,chunk=512,cache=cap)
                for a,b in zip(cached,fresh):
                    self.assertEqual(a["edges"],2550)
                    self.assertEqual(a["energy"],b["energy"])
                    self.assertEqual(a["forces"],b["forces"])
                    self.assertEqual(b["geometry"],[0,0,5*passes,0])
                    size,count,builds,hits=a["geometry"]
                    self.assertLessEqual(size,cap*1024**2)
                    self.assertEqual((count,builds,hits),(keep,keep+(5-keep)*passes,keep*(passes-1)))

    def test_one_chunk_despite_larger_reserve(self):
        x = np.zeros((65,3))
        x[:,0] = np.arange(65)*1.3
        for model,passes in zip(self.models,(10,22)):
            a,b=evaluate(model,[x,x*10],z=",".join(["8"]*65),cache=0)
            self.assertTrue(0<a["edges"]<=4096)
            self.assertEqual(a["geometry"],[0,1,1,passes-1])
            self.assertEqual(b["geometry"],[0,0,0,0])

    def test_invalid_chunk_and_legacy_format(self):
        with self.assertRaisesRegex(ValueError,"chunk"):
            evaluate(self.models[0],[XYZ],chunk=513)
        old = Path(self.temp.name)/"legacy"
        old.write_bytes(b"NETUMA01"+bytes(256))
        with self.assertRaisesRegex(ValueError,"NETUMA02"):
            evaluate(old,[XYZ])

    def test_directional_derivative(self):
        direction = np.random.default_rng(19).normal(size=(3, 3))
        direction /= np.linalg.norm(direction)
        for model in self.models:
            for h in (0.01, 0.004, 0.002):
                base, plus, minus = evaluate(model, [XYZ, XYZ+h*direction, XYZ-h*direction])
                fd = (minus["energy"]-plus["energy"])/(2*h)
                self.assertAlmostEqual(fd, np.dot(base["forces"], direction.ravel()), delta=0.0004)

    def test_geometry_reuse_lasts_one_evaluation(self):
        frames = [XYZ, XYZ*1.08, XYZ*10, XYZ[:,::-1], XYZ]
        for model in self.models:
            cached = evaluate(model,frames)
            fresh = evaluate(model,frames,recompute=True)
            self.assertEqual(cached,fresh)
            self.assertNotEqual(cached[0]["forces"],cached[1]["forces"])
            self.assertEqual(cached[0]["forces"],cached[-1]["forces"])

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
        fixture(m, MEDIUM, tiny=True)
        isolated, periodic, restored = evaluate(m, [
            np.zeros(3), np.r_[np.zeros(3), 5.*np.eye(3).ravel()], np.zeros(3)], z="8")
        self.assertAlmostEqual(isolated["energy"], 0.8)
        self.assertEqual(isolated["forces"], [0]*3)
        self.assertEqual(periodic["edges"], 6)
        self.assertEqual(restored["edges"], 0)

    def test_degenerate_shell_is_not_truncated(self):
        # A single-atom cubic crystal has degenerate high coordination shells.
        m = Path(self.temp.name) / "shell"
        fixture(m, SMALL, tiny=True)
        row, = evaluate(m, [np.r_[np.zeros(3), 1.1*np.eye(3).ravel()]], z="6")
        d2 = np.sum((np.indices((13,13,13))-6)**2,axis=0).ravel()
        d2 = sorted(d for d in d2 if d and d*1.21<=36)
        expected = sum(d<=d2[300] for d in d2)
        self.assertGreater(expected,300)
        self.assertEqual(row["edges"],expected)

    def test_reject_overflow_before_integer_grid_conversion(self):
        huge = XYZ.copy()
        huge[0, 0] = 1e12
        for frame in (huge, np.vstack((huge, np.eye(3)*20)),
                      np.vstack((XYZ, np.eye(3)*1e15))):
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "coordinate|cell"):
                evaluate(self.models[0], [frame], search="cells")

    def test_invalid_inputs(self):
        m = self.models[0]
        with self.assertRaisesRegex(ValueError, "atom|element|number"):
            evaluate(m, [XYZ], z="100,8,1")
        with self.assertRaisesRegex(ValueError, "singular"):
            evaluate(m, [np.vstack((XYZ, np.zeros((3, 3))))])
        bad = m.with_suffix(".broken")
        bad.write_bytes(m.read_bytes()[:-16])
        with self.assertRaisesRegex(ValueError, "truncated|size|bounds|weight|invalid|Invalid"):
            evaluate(bad, [XYZ])
