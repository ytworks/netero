"""Exercise the CUDA search decision on CPU without accelerator headers or libraries."""
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SearchStatusTests(unittest.TestCase):
    def test_no_device_trap_for_bad_input(self):
        source = (ROOT / "src/cuda/chunks.cuh").read_text()
        self.assertNotIn("__trap(", source[source.index("void finishSearch"):source.index("void setWindow")])

    def test_search_fault_survives_a_new_frame_until_acknowledged(self):
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "search_status"
            subprocess.run(["c++", "-std=c++17", "-Isrc/core", "-Isrc/cuda", "-x", "c++", "-",
                            "-o", exe], cwd=ROOT, check=True, text=True, input=r"""
#include "search_status.h"
#include <cassert>
#include <climits>
#include <initializer_list>
using namespace netero::cuda_native;
int main() {
    SearchStatus first{}, second{};
    first.degree=4;
    first.finish(3,1,4,4);
    assert(!first.invalid && first.total==4 && !first.rebuild);
    for (auto code : {BadCoordinates,BadCell,DegreeOverflow,EdgeOverflow}) {
        first.invalid=(code==BadCoordinates || code==BadCell)?int(code):0;
        first.degree=code==DegreeOverflow?5:4;
        first.finish(3,code==EdgeOverflow?2:1,4,4);
        assert(first.invalid==code && !first.total && first.rebuild);
        first.begin();
        first.degree=1;
        first.finish(0,1,4,4);
        assert(first.invalid==code && !first.total && first.rebuild);
        second.finish(0,0,4,4);
        assert(!second.invalid && !second.total && !second.rebuild);
        first.invalid=0;  // Host acknowledged the error.
        first.begin();
        assert(first.rebuild);
        first.finish(0,1,4,4);
        assert(!first.invalid && !first.rebuild && first.total==1);
    }
    first.finish(INT_MAX,1,4,INT_MAX);
    assert(first.invalid==EdgeOverflow && !first.total && first.rebuild);
    assert(validPosition({0,1,-2}) && !validPosition({1e20f,0,0}));
    assert(!validPosition({NAN,0,0}) && !validPosition({0,INFINITY,0}));
}
""")
            subprocess.run([exe], check=True)
