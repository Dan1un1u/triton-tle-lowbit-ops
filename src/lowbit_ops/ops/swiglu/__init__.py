"""Fused expert SwiGLU and dynamic per-row INT8 quantization."""

import torch

from .contract import input_shape


def swiglu_int8(preactivation, *, out=None, implementation="auto"):
    """Return INT8 [M,H] codes and FP32 [M] scales for contiguous [M,2H]."""
    from ...dispatch import select_swiglu

    rows, width = input_shape(preactivation)
    device = preactivation.device
    if out is None:
        codes = torch.empty((rows, width), device=device, dtype=torch.int8)
        scale = torch.empty(rows, device=device, dtype=torch.float32)
    else:
        codes, scale = out
        if (codes.shape != (rows, width) or codes.dtype != torch.int8
                or scale.shape != (rows,) or scale.dtype != torch.float32
                or codes.device != device or scale.device != device
                or not codes.is_contiguous() or not scale.is_contiguous()):
            raise ValueError("out must contain contiguous INT8 [M,H] and FP32 [M] on the same device")
    launcher = select_swiglu(preactivation, codes, scale, implementation)
    if launcher is not None:
        launcher(preactivation, codes, scale)
    return codes, scale
