"""Resolve a kernel family from the input tensor's PyTorch device."""
from functools import lru_cache
from importlib import import_module


def kernel_family(device):
    if device.type == "npu":
        return "npu"
    if device.type in ("cuda", "musa", "hip"):
        return "gpu"
    raise ValueError(f"No lowbit kernel family registered for device type {device.type!r}")


@lru_cache(maxsize=None)
def _load(package, family):
    return import_module(f"{package}.{family}")


def family_kernels(package, device):
    return _load(package, kernel_family(device))
