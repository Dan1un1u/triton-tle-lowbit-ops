"""Independent PyTorch implementation of the FP16/BF16 to INT8 contract."""

import torch
from torch.nn import functional as F

from .contract import input_shape


def swiglu_int8_reference(preactivation):
    """Compute the rounded activation, then quantize each routed row."""
    input_shape(preactivation)
    gate, up = preactivation.float().chunk(2, dim=-1)
    value = (F.silu(gate) * up).to(preactivation.dtype).float()
    scale = value.abs().amax(dim=-1) / 127.0
    divisor = torch.where(scale > 0, scale, 1.0)
    codes = (value / divisor[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes, scale
