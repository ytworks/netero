import subprocess
import tempfile
import unittest
from pathlib import Path


class SegmentsTest(unittest.TestCase):
    def test_forward_reverse_and_inactive_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'segments'
            subprocess.run(['c++', '-std=c++17', '-Isrc/core', 'tests/native/segments.cpp',
                            '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)
