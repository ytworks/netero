"""Load the platform-independent Force, XML proxy and Reference factory."""

import sys
from functools import cache
from pathlib import Path

import openmm


@cache
def _load_library(name):
    if openmm.Platform.getOpenMMVersion() != "8.6.1":
        raise RuntimeError("Netero requires OpenMM 8.6.1")
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    library = Path(__file__).with_name(f"lib{name}{suffix}")
    if not library.is_file():
        raise ImportError(f"Missing native library {library}. Check the wheel and NETERO_CUDA setting.")
    openmm.Platform.loadPluginLibrary(str(library))
    return str(library)


_load_library("OpenMMUma")
from .bindings import UmaForce  # noqa: E402,F401
