"""Check SM120 compiler and cubin accounting entirely from saved text."""

import unittest

from tools.resources import inspect_kernels


# ptxas and cuobjdump do not guarantee the same output order. The stack is
# deliberately nonzero for a kernel with no register spills.
COMPILER = """
  ptxas info    : Compiling entry function '_Z3mixIfEvPT_' for 'sm_120'
  ptxas info    : Function properties for _Z3mixIfEvPT_
      192 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
  ptxas info    : Used 72 registers, used 1 barriers, 128 bytes smem
  ptxas info    : Compiling entry function '_Z3mixIdEvPT_' for 'sm_120'
  ptxas info    : Function properties for _Z3mixIdEvPT_
      48 bytes stack frame, 24 bytes spill stores, 32 bytes spill loads
  ptxas info    : Used 110 registers, used 0 barriers
"""
DUMP = """
Fatbin elf code:
arch = sm_120
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:0
 Function _Z3mixIdEvPT_:
  REG:110 STACK:48 SHARED:0 LOCAL:0 CONSTANT[0]:392
 Function _Z3mixIfEvPT_:
  REG:72 STACK:192
  SHARED:128 LOCAL:0 CONSTANT[0]:394
"""


class Resources(unittest.TestCase):
    def test_matched_by_exact_symbol_and_spill_counts(self):
        rows = {r["symbol"]: r for r in inspect_kernels(COMPILER, DUMP)}
        # A single architecture-selected cubin can omit the fatbin preamble.
        plain = DUMP[DUMP.index("Resource usage:"):]
        self.assertEqual(inspect_kernels(COMPILER, plain), list(rows.values()))
        a, b = rows["_Z3mixIfEvPT_"], rows["_Z3mixIdEvPT_"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(a["registers"], 72)
        self.assertEqual(a["shared_bytes"], 128)
        self.assertEqual(a["stack_bytes"], 192)
        self.assertFalse(a["spills"])
        self.assertTrue(b["spills"])
        self.assertEqual(b["spill_store_bytes"], 24)
        self.assertEqual(b["spill_load_bytes"], 32)

    def test_missing_resources_or_spills_are_never_reported_as_zero(self):
        for compiler, dump in [
            ("", DUMP), (COMPILER, ""), (COMPILER, DUMP.replace("SHARED:128", "")),
            (COMPILER.replace("0 bytes spill loads", ""), DUMP),
            (COMPILER, DUMP.replace("sm_120", "sm_90")),
            (COMPILER, DUMP.replace("mixId", "mixIx")),
        ]:
            with self.subTest(compiler=compiler, dump=dump), self.assertRaises(ValueError):
                inspect_kernels(compiler, dump)
