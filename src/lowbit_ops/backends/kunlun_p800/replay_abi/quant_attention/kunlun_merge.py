"""FP32 reduction of P800 Attention split numerators."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_split_sum(partial, weights, out, width: tl.constexpr,
                        splits: tl.constexpr, block: tl.constexpr, apply_weights: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row = index // width
    channel = index % width
    result = tl.zeros((block,), tl.float32)
    for split in range(splits):
        value = tl.load(partial + (row * splits + split) * width + channel)
        if apply_weights:
            value *= tl.load(weights + row * splits + split)
        result += value
    tl.store(out + index, result)


def weighted_split_sum(partial, weights, out=None):
    """Sum FP32 split numerators, optionally applying per-row weights."""
    rows, splits, width = partial.shape
    if out is None:
        out = torch.empty((rows, width), device=partial.device, dtype=torch.float32)
    count = rows * width
    if count:
        # Use a power-of-two divisor so every program can load and store a full tile.
        block = min(count & -count, 8192)
        if block < 2048:
            block = min(block, 128)
        _weighted_split_sum[(count // block,)](
            partial, weights, out, width, splits, block, weights is not None,
            per_op_decision=False, enable_fp_fusion=False,
        )
    return out
