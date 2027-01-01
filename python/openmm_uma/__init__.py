"""Netero UMA. Importing the package never probes platforms or devices."""

from .api import MLPotential

__all__ = ["MLPotential", "UmaForce", "load_cuda_plugin", "create_integrator"]


def load_cuda_plugin():
    """Register the optional CUDA kernels for this process."""
    from .native import _load_library

    return _load_library("OpenMMUmaCUDA")


def __getattr__(name):
    if name == "UmaForce":
        from .native import UmaForce

        return UmaForce
    if name == "create_integrator":
        from .cupotential import create_integrator

        return create_integrator
    raise AttributeError(name)
