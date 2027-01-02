"""Offline checks for the two packaged water boxes. No OpenMM import."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from tools.solvated import ROOT, verified, cell


class SolvatedDataTests(unittest.TestCase):
    def test_periodic_width_uses_full_precision(self):
        a, b, c = cell("complex", 5.13)
        self.assertEqual(a, (5.13, 0, 0))
        self.assertEqual(b, (0, 5.13, 0))
        self.assertEqual(c[:2], (2.565, 2.565))
        self.assertAlmostEqual(c[2], 5.13 / 2**.5)
        self.assertEqual(cell("ligand", 2.0)[2], (0, 0, 2.0))
        for name, width in (("bad", 3), ("complex", 2.1), ("ligand", 1.8)):
            with self.assertRaises(ValueError):
                cell(name, width)

    def test_changed_input_rejected_before_openmm(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "input"
            path.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "hash"):
                verified(path, "0"*64)

    def test_packaged_pair_has_one_identical_ligand(self):
        manifest = json.loads((ROOT / "sources.json").read_text())
        for filename, digest in manifest["sha256"].items():
            verified(ROOT / filename, digest)
        names = []
        for name, count in (("ligand", 0), ("complex", 60)):
            doc = manifest["cases"][name]
            pdb = gzip.decompress((ROOT / (name+".pdb.gz")).read_bytes()).decode()
            rows = [s for s in pdb.splitlines() if s.startswith(("ATOM  ", "HETATM"))]
            self.assertEqual(len(rows), doc["atoms"])
            self.assertEqual(sum(s[12:16].strip()=="CA" for s in rows), count)
            labels = [s[12:16].strip() for s in rows if s[17:20]=="8W9"]
            self.assertEqual(len(set(labels)), 27)
            names.append(labels)
        self.assertEqual(*names)
