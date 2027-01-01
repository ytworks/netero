"""Static schedule checks. No native module or accelerator dependency."""

import json
import subprocess
import sys
import unittest

from tools.layout import estimate


class LayoutTests(unittest.TestCase):
    def test_force_pass_includes_replayed_initial_radial_and_spectral_input(self):
        for model, edge, node, node_replay in (
            ("uma-s-1p2p1", 30_359_552, 5_374_464, 1_441_792),
            ("uma-m-1p1", 290_914_304, 35_521_024, 9_502_720),
        ):
            work = estimate(model, 500, 50_000)["dense_flops"]
            original = edge*50_000 + node*500
            self.assertEqual(work["forward"], original//2)
            self.assertEqual(work["adjoint"], original//2)
            self.assertEqual(work["recompute"], (edge//2)*50_000 + node_replay*500)
            self.assertEqual(work["force_call"], original + work["recompute"])

    def test_full_width_arenas_and_geometry(self):
        for model, node, edge, rotation in (
            ("uma-s-1p2p1", 16_896, 10_176, 35),
            ("uma-m-1p1", 84_480, 20_096, 115),
        ):
            sizes = estimate(model, 500, 50_000, 4096)["bytes"]
            self.assertEqual(sizes["nodes"], 4*500*node)
            self.assertEqual(sizes["chunk"], 4*4096*edge)
            self.assertEqual(sizes["arena"], sizes["nodes"] + sizes["chunk"])
            self.assertEqual(sizes["rotation_jets"], 16*4096*rotation)
            self.assertEqual(sizes["edge_derivatives"], 12*4096)
            self.assertEqual(sizes["active_edges"], 24*50_000)
            self.assertEqual(sizes["reserved_neighbor_lists"], (20+24)*500**2)

    def test_capacity_is_a_checked_device_index(self):
        with self.assertRaisesRegex(ValueError, "32-bit"):
            estimate("uma-s-1p2p1", 46_341, 1)

    def test_geometry_cache_reservation_and_active_frame(self):
        for model, stride, slots, passes in (
            ("uma-s-1p2p1", 2_318_208, 115, 10),
            ("uma-m-1p1", 7_561_088, 35, 22),
        ):
            for edges, chunks in ((50_000, 13), (100_000, 25)):
                row = estimate(model, 1000, edges)
                self.assertEqual(row["geometry_cache_mib"], 256)
                self.assertEqual(row["bytes"]["geometry_slot"], stride)
                self.assertEqual(row["bytes"]["geometry_cache_reserved"], slots*stride)
                self.assertEqual(row["bytes"]["geometry_cache_used"], (chunks-1)*stride)
                self.assertEqual(row["geometry_cached_chunks"], chunks)
                self.assertEqual(row["geometry_builds"], chunks)
                self.assertEqual(row["geometry_reuses"], (passes-1)*chunks)

    def test_partial_cache_does_not_reuse_rolling_scratch(self):
        uncached = estimate("uma-m-1p1", 1000, 100_000, recompute=True)
        for limit, kept, builds, reuses in (
            (0, 0, 550, 0), (64, 8, 382, 168), (128, 17, 193, 357), (256, 25, 25, 525)
        ):
            row = estimate("uma-m-1p1", 1000, 100_000, geometry_cache_mib=limit)
            self.assertEqual(row["geometry_cached_chunks"], kept)
            self.assertEqual(row["geometry_builds"], builds)
            self.assertEqual(row["geometry_reuses"], reuses)
            self.assertEqual(row["bytes"]["arena"], uncached["bytes"]["arena"])
            self.assertEqual(row["dense_flops"], uncached["dense_flops"])
            self.assertLessEqual(row["bytes"]["geometry_cache_used"], row["bytes"]["geometry_cache_reserved"])
            self.assertLessEqual(row["bytes"]["geometry_cache_reserved"], limit*2**20)
        self.assertEqual(uncached["geometry_builds"], 550)
        self.assertEqual(uncached["bytes"]["geometry_cache_reserved"], 0)

    def test_actual_edges_drive_reuse_at_zero_budget(self):
        for edges, kept, builds, reuses in (
            (0, 0, 0, 0), (4096, 1, 1, 21), (4097, 0, 44, 0),
        ):
            row = estimate("uma-m-1p1", 65, edges, geometry_cache_mib=0)
            self.assertEqual(row["geometry_cached_chunks"], kept)
            self.assertEqual(row["geometry_builds"], builds)
            self.assertEqual(row["geometry_reuses"], reuses)
            self.assertEqual(row["bytes"]["geometry_cache_used"], 0)
        row = estimate("uma-m-1p1", 65, 4096, recompute=True)
        self.assertEqual(row["geometry_builds"], 22)
        self.assertEqual(row["geometry_reuses"], 0)
        # 65² admits two chunks, so only one extra slot is reserved.
        row = estimate("uma-m-1p1", 65, 4096)
        self.assertEqual(row["bytes"]["geometry_cache_reserved"], row["bytes"]["geometry_slot"])
        self.assertEqual(row["bytes"]["geometry_cache_used"], 0)
        for bad in (-1, True, 2.2, 2**31):
            with self.assertRaisesRegex(ValueError, "geometry_cache_mib"):
                estimate("uma-m-1p1", 65, 4096, geometry_cache_mib=bad)

    def test_tail_changes_dense_work_without_growing_scratch(self):
        for chunk in (512, 1024, 2048, 4096):
            a = estimate("uma-m-1p1", 100, chunk, chunk)
            b = estimate("uma-m-1p1", 100, chunk+1, chunk)
            self.assertEqual(a["bytes"]["arena"], b["bytes"]["arena"])
            self.assertEqual(b["active_chunks"], 2)
            self.assertEqual(a["padded_edges"], chunk)
            self.assertEqual(b["padded_edges"], 2*chunk)
            self.assertEqual(a["dense_flops"]["force_call"], a["padded_force_flops"])
            self.assertGreater(b["padded_force_flops"], b["dense_flops"]["force_call"])

    def test_capacity_roundup_periodic_images_and_no_neighbors(self):
        self.assertEqual(estimate("uma-s-1p2p1", 6, 30)["width"], 48)
        self.assertEqual(estimate("uma-m-1p1", 1, 50, capacity=54)["width"], 64)
        empty = estimate("uma-s-1p2p1", 10, 0)
        self.assertEqual(empty["padded_edges"], 0)
        self.assertEqual(empty["dense_flops"]["force_call"], (5_374_464+1_441_792)*10)
        with self.assertRaises(ValueError):
            estimate("uma-m-1p1", 1, 50)
        with self.assertRaises(ValueError):
            estimate("uma-s-1p2p1", 0, 0)
        with self.assertRaises(ValueError):
            estimate("uma-s-1p2p1", 5, 3, 3000)

    def test_cli_without_site_packages(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "tools.layout", "--atoms", "500", "--edges", "50000",
             "--chunk-size", "512", "4096", "--geometry-cache-mib", "64", "--recompute", "--json"],
            capture_output=True, text=True, check=True,
        )
        rows = json.loads(result.stdout)
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["model"] for row in rows}, {"uma-s-1p2p1", "uma-m-1p1"})
        self.assertEqual({row["geometry_cache_mib"] for row in rows}, {64})
        self.assertEqual({row["geometry_reuses"] for row in rows}, {0})
