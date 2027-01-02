"""Exercise the CPU C++ loader without linking the evaluator, OpenMM, or CUDA."""
from dataclasses import replace
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from tools.uma.checkpoint import synthetic_tasks
from tools.uma.convert import task_parameters
from tools.uma.fixture import RandomWeights
from tools.uma.lower import MEDIUM, SHAPES, SMALL, TASKS, write_model


class Specialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.exe = cls.root / "probe"
        subprocess.run(["c++", "-std=c++17", "-Isrc/core", "tests/uma/model_probe.cpp",
                        "src/core/model.cpp", "-o", cls.exe], check=True)
        cls.manifests = {}
        for family in (SMALL, MEDIUM):
            tasks = synthetic_tasks(family)
            for task in tasks:
                if task["name"] == "omat_energy":
                    task["normalizer"]["mean"] = .125
                if task["name"].startswith("omat_"):
                    task["normalizer"]["rmsd"] = 2.5
            constants = task_parameters(tasks, family, {"omol_elem_refs": {8: {0: -11., -1: -19.}}})
            shape = replace(SHAPES[family], channels=8, experts=4, basis=8)
            path = cls.root / family
            cls.manifests[family] = write_model(path, shape, RandomWeights(41), constants, {})
            # The native loader must be self-contained.
            Path(str(path) + ".json").unlink()

    def read(self, family, z, task="omol", charge=0, spin=1, error=None):
        output = self.root / "weights"
        result = subprocess.run([self.exe, self.root / family, output, task, str(charge), str(spin),
                                 *map(str, z)], capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        meta, *tensors = result.stdout.splitlines()
        data = {}
        with output.open("rb") as f:
            for line in tensors:
                key, length = line.split()
                data[key] = np.fromfile(f, dtype="<f4", count=int(length))
            self.assertEqual(f.read(), b"")
        return list(map(float, meta.split())), data

    def test_router_and_unexpanded_complex_coefficients_match_numpy(self):
        # A separate dense NumPy calculation from source tensors, including
        # two distinct compositions, charge, spin and every task head.
        for family in (SMALL, MEDIUM):
            path = self.root / family
            records = self.manifests[family]["parameters"]

            def raw(name):
                table = records[name]
                return np.fromfile(path, dtype="<f4", count=np.prod(table["shape"]),
                                   offset=table["offset_bytes"]).reshape(table["shape"])

            def mlp(name, x):
                y = raw(name + ".weight") @ x + raw(name + ".bias")
                return y / (1 + np.exp(-y))

            for index, task in enumerate(TASKS[family]):
                z = [1, 6, 7, 8] if index % 2 else [8, 1, 1]
                q, spin = (1, 2) if index % 2 else (-1, 3)
                meta, data = self.read(family, z, task, q, spin)
                self.assertEqual(meta[:4], [len(z), SHAPES[family].layers, 8, 8])
                self.assertAlmostEqual(meta[4], 2.5 if task == "omat" else 1.342)
                self.assertAlmostEqual(meta[5], .1*sum(z) + (.125 if task == "omat" else 0))
                inputs = np.concatenate([raw("backbone.charge_embedding.rand_emb.weight")[q+100],
                                         raw("backbone.spin_embedding.rand_emb.weight")[spin],
                                         raw(f"backbone.dataset_embedding.dataset_emb_dict.{task}.weight")[0]])
                csd = mlp("backbone.mix_csd", inputs)
                comp = raw("backbone.composition_embedding.weight")[z].mean(axis=0)
                y = np.concatenate([comp, csd])
                for layer in (0, 2, 4):
                    y = mlp(f"backbone.routing_mlp.{layer}", y)
                alpha = np.exp(y-y.max())
                alpha = alpha/alpha.sum() + .005
                np.testing.assert_allclose(data["csd"], csd, atol=1e-7)
                np.testing.assert_allclose(data["alpha"], alpha, atol=1e-7)
                self.assertAlmostEqual(float(data["alpha"].sum()), 1.02, places=5)
                self.assertEqual(data["backbone.sphere_embedding.weight"].size, 100*8)
                for name, actual in data.items():
                    if name in ("alpha", "csd"):
                        continue
                    original = raw(name)
                    if name.endswith(".weights"):
                        original = (original[index] if name.startswith("output_heads.")
                                    else np.einsum("e,eoi->oi", alpha, original))
                    np.testing.assert_allclose(actual, original.ravel(), atol=1e-7,
                                               err_msg=f"{family} {task} {name}")

    def test_single_atom_legacy_table_is_charge_specific(self):
        for charge, expected in ((0, -11.), (-1, -19.), (1, None)):
            meta, _ = self.read(MEDIUM, [8], charge=charge)
            self.assertEqual(meta[6:], [1, int(expected is not None), expected or 0])
        meta, _ = self.read(SMALL, [8])
        self.assertEqual(meta[6:], [0, 0, 0])

    def test_invalid_conditions(self):
        self.read(MEDIUM, [8], task="oc22", error="unsupported task")
        self.read(SMALL, [0], error="atomic number")
        self.read(SMALL, [100], error="atomic number")
        self.read(MEDIUM, [8], spin=101, error="spin")
        self.read(SMALL, [8], charge=-101, error="charge")

    def test_malformed_file_and_old_format_are_rejected(self):
        data = (self.root / SMALL).read_bytes()
        name = "backbone.sphere_embedding.weight"
        offset = self.manifests[SMALL]["parameters"][name]["offset_bytes"]
        corruptions = {
            "NETUMA02": b"NETUMA01" + data[8:],
            "extent": data[:offset-12] + struct.pack("<I", 1 << 31) + data[offset-8:],
            "nonfinite": data[:offset] + struct.pack("<f", np.nan) + data[offset+4:],
            "payload size": data[:-1],
            "trailing": data + b"extra",
        }
        for error, damaged in corruptions.items():
            with self.subTest(error=error):
                (self.root / "broken").write_bytes(damaged)
                self.read("broken", [8, 1, 1], error=error)
