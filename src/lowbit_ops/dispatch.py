"""Resolve the SwiGLU launcher before device execution or graph replay."""

from functools import cache

import torch


@cache
def _is_tiangai(device):
    return torch.cuda.get_device_name(device) == "Iluvatar BI-V150"


def select_swiglu(preactivation, codes, scale, implementation="auto"):
    """Return the actual launch function for these buffers, or None for zero rows."""
    if implementation not in ("auto", "portable", "specialized"):
        raise ValueError(f"Unknown SwiGLU implementation: {implementation!r}")
    rows = preactivation.shape[0]
    if rows == 0:
        return None
    device = preactivation.device
    if device.type == "cpu":
        raise ValueError("SwiGLU kernel requires an accelerator; use swiglu_int8_reference on CPU")
    if device.type == "npu":
        from .backends.ascend_910c.swiglu import launch_portable_rows, select_launcher
        candidate = select_launcher(preactivation, codes, scale, portable=implementation == "portable")
        if candidate is not None:
            return candidate
        if implementation != "specialized":
            return launch_portable_rows
    if implementation != "portable" and device.type == "cuda" and _is_tiangai(device):
        from .backends.tiangai150.swiglu import select_launcher
        candidate = select_launcher(preactivation, codes)
        if candidate is not None:
            return candidate
    if implementation == "specialized":
        raise ValueError(f"No standalone SwiGLU specialization for {device}, "
                         f"{tuple(preactivation.shape)}, {preactivation.dtype} and this alignment")
    from .ops.swiglu.kernels import launch_rows
    return launch_rows
