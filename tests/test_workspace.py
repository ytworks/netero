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
}
""")
            subprocess.run([str(exe)], check=True)
