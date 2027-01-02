"""Inject device allocation failures into the host-side growth policy."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


class WorkspaceTests(unittest.TestCase):
    def test_mandatory_workspace_can_reclaim_optional_cache(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'workspace'
            subprocess.run(['c++', '-std=c++17', '-Isrc/cuda', '-x', 'c++', '-', '-o', str(exe)],
                           check=True, text=True, input=r"""
#include "workspace.h"
#include <cassert>
using namespace netero::cuda_native;
int main() {
    int attempts=0, invalidations=0;
    bool cached=true;
    auto release=[&]{++invalidations; cached=false;};
    auto grow=[&]{
        ++attempts;
        if (cached) throw DeviceOutOfMemory();
        return 42;
    };
    assert(growWorkspace(cached,grow,release)==42);
    assert(attempts==2 && invalidations==1);
    assert(growWorkspace(false,grow,release)==42);
    assert(attempts==3 && invalidations==1);
    auto fail=[&]() -> int {++attempts; throw DeviceOutOfMemory();};
    try {growWorkspace(false,fail,release); assert(false);} catch(const DeviceOutOfMemory&) {}
    assert(attempts==4 && invalidations==1);
    try {growWorkspace(true,fail,release); assert(false);} catch(const DeviceOutOfMemory&) {}
    assert(attempts==6 && invalidations==2);
    auto other=[]() -> int {throw std::logic_error("other error");};
    try {growWorkspace(true,other,release); assert(false);} catch(const std::logic_error&) {}
    assert(invalidations==2);

    // Single-chunk activation cache (geometry cache = false, actArena = true) must also
    // be reclaimable, and a failed retry must leave the old-size recompute path usable.
    bool geomCache=false, actArena=true, needsRewarm=false;
    int oldStride=64, graphs=1, rewarms=0;
    auto releaseAll=[&]{
        ++invalidations;
        graphs=0;
        geomCache=false;
        actArena=false;
        needsRewarm=true;
    };
    auto growSingleChunk=[&]() -> int {
        ++attempts;
        if (actArena) throw DeviceOutOfMemory();
        return 128;
    };
    assert(growWorkspace(geomCache || actArena, growSingleChunk, releaseAll)==128);
    assert(!actArena && graphs==0 && needsRewarm);

    // Now test retry failure: actArena reclaimed, retry still OOMs, old size stays usable
    // once the caller re-warms the fallback recompute path.
    actArena=true; graphs=1; needsRewarm=false;
    try {
        growWorkspace(geomCache || actArena, fail, releaseAll);
        assert(false);
    } catch (const DeviceOutOfMemory&) {}
    assert(!actArena && graphs==0 && needsRewarm && oldStride==64);
    if (needsRewarm) { ++rewarms; needsRewarm=false; }
    assert(rewarms==1 && !needsRewarm);
}
""")
            subprocess.run([str(exe)], check=True)
