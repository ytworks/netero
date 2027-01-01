"""Synthetic trace accounting tests, independent of the CUDA installation."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from benchmarks.profile import partition, stage, trace


class ProfileTests(unittest.TestCase):
    def test_exclusive_wall_accounting(self):
        intervals = [(-1, 4, "mm"), (3, 7, "mm"), (5, 8, "gemm"), (9, 14, "transfer")]
        self.assertEqual(
            partition(intervals, 0, 10), {"mm": 5, "overlap": 2, "gemm": 1, "gap": 1, "transfer": 1}
        )
        self.assertEqual(stage("netero::cuda_native::customGemm<true>"), "backward")
        self.assertEqual(stage("netero::cuda_native::compute<false, 11>"), "rotation")
        self.assertEqual(stage("unclassified"), "unknown")

    def test_ignore_warmup_and_count_gpu_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript("""
                    CREATE TABLE StringIds(id, value);
                    INSERT INTO StringIds VALUES(1, 'steady'),(2,'buildCandidates'),(3,'customGemm<false>');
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
