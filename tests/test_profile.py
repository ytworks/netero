"""Synthetic trace accounting tests, independent of the CUDA installation."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.profile import analyze, partition, stage, trace


class ProfileTests(unittest.TestCase):
    def test_exclusive_wall_accounting(self):
        intervals = [(-1, 4, "mm"), (3, 7, "mm"), (5, 8, "gemm"), (9, 14, "transfer")]
        self.assertEqual(
            partition(intervals, 0, 10), {"mm": 5, "overlap": 2, "gemm": 1, "gap": 1, "transfer": 1}
        )

    def test_names_from_chunked_cuda_execution(self):
        for label, names in {
            "neighbors": ("selectLimits", "compact<false>", "finishSearch", "buildCandidates",
                          "neighborsSmallN"),
            "control": ("setRebuild", "setWindow", "setSlot", "setSlotSingle", "eagerWindow"),
            "edge_sort": ("boundaries", "sortEdges"),
            "rotation": ("rotations", "bulk<struct netero::GatherRadial>", "gatherRadialFast"),
            "features": ("bulk<netero::Features>",),
            "aggregation": ("bulk<netero::Segments>", "segmentsFast<false, false>"),
            "backward": ("perRow<netero::ScatterGrad>", "perRow<netero::GatherGrad>",
                         "perRow<netero::FeatureGrad>", "bulk<netero::PairForce>",
                         "bulk<netero::Seed>", "tiled<true>", "so3Fast<true, false>",
                         "so3GroupedFast<true, false>", "gatherGradFast",
                         "scatterGradFast<false, true>", "featureGradFast",
                         "batchedNormalizeL0Fast<true, false>", "headBackSeedActFast"),
            "gemm": ("tiled<false>", "so3Fast<false, true>", "so3GroupedFast<false, true>",
                     "addBias", "quantize3Slabs", "combine3Mx3N<false, false>", "transposeF32",
                     "transposeBatchF32", "packFirstBasis", "sgemm128x64_nn<4>",
                     "sgemm128x32_nn<4>", "sgemm64x64_nn<4>", "reduceSplitKPred<4>",
                     "smallLinearFast<0>", "smallLinearFast<1>", "smallLinearSplitK4Fast",
                     "headEnergyDotFast"),
            "other_uma": ("bulk<netero::Gate>", "perRow<netero::Normalize>", "reduceEnergy",
                          "normalizeL0Fast<false, false>", "normalizeLFast<false, true, false>",
                          "batchedNormalizeL0Fast<false, false>", "gateFast<false, false>",
                          "balanceSmallN", "normalizeLHeadBackFast<4>"),
        }.items():
            for name in names:
                with self.subTest(kernel=name):
                    self.assertEqual(stage(f"void netero::cuda_native::{name}(int, ...)"), label)

    def test_device_library_and_adapter_names(self):
        for name, label in {
            "void cub::CUB_300::DeviceScanKernel<...>": "neighbors",
            "void cub::detail::scan::DeviceScanInitKernel<...>": "neighbors",
            "cub::DeviceRadixSortUpsweepKernel<...>": "edge_sort",
            "netero::(anonymous namespace)::gatherPositions<double>(...)": "adapter",
            "netero::(anonymous namespace)::addForces(...)": "adapter",
            "cutlass::Kernel<gemm::...>": "gemm",
            "nvjet_sm120_bii_mma_192x144x128_2_48x72x128_tmaAB_alignCD4_bz_TNNN": "gemm",
            "cupotential::CudaLangevinMiddleKernel": "integration",
            "cupotential::NonbondedKernel": "mm",
            "third_party::tiled<true>": "unknown",
            "third_party::DeviceScanKernel<...>": "unknown",
        }.items():
            with self.subTest(kernel=name):
                self.assertEqual(stage(name), label)

    def test_profile_must_use_same_geometry_and_edge_policies(self):
        trial = dict(case="D", conditions="same", revision="same", gpu_uuid="same", steps=1000,
                     backend="custom", math_mode="fp32", chunk_size=512, graph=True, search="auto",
                     geometry_policy="bounded_frame_cache", geometry_cache_mib=256,
                     edge_checkpointing="recompute_per_chunk",
                     gemm_plan="backend=cublaslt;math=fp32;ozaki_plans=0;batched_plans=0")
        with tempfile.TemporaryDirectory() as tmp, patch(
            "benchmarks.profile.write", return_value={"fastest": "D"}
        ):
            folder = Path(tmp)
            profile = folder / "profile"
            profile.mkdir()
            (folder / "D-0.json").write_text(json.dumps(trial))
            for key in ("geometry_policy", "edge_checkpointing", "gemm_plan", "geometry_cache_mib"):
                (profile / "D-0.json").write_text(json.dumps(dict(trial, **{key: "mismatch"})))
                with self.assertRaisesRegex(ValueError, key):
                    analyze(folder, profile)

    def test_ignore_warmup_and_count_gpu_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript("""
                    CREATE TABLE StringIds(id, value);
                    INSERT INTO StringIds VALUES(1, 'steady'),(2,'netero::cuda_native::buildCandidates'),
                        (3,'void netero::cuda_native::tiled<false>(...)');
                    CREATE TABLE NVTX_EVENTS(start, end, text, textId);
                    INSERT INTO NVTX_EVENTS VALUES(10000,30000,NULL,1);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, demangledName);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,10000,2),(11000,13000,2),(13000,21000,3);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end);
                    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(20000,24000);
                """)
                self.assertEqual(
                    trace(path, 2),
                    {"gap": 3.5, "neighbors": 1, "gemm": 3.5, "overlap": 0.5, "transfer": 1.5},
                )
                conn.execute("DELETE FROM NVTX_EVENTS")
                conn.commit()
                with self.assertRaisesRegex(ValueError, "steady"):
                    trace(path, 2)
