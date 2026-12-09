"""Fuse the W8A8 O-projection per-token encoder for BW1000."""

import torch
import triton
import triton.language as tl

from lowbit_ops.quantization.tensors import QuantizedRows


@triton.jit
def _encode_o_projection(Source, Codes, Scales, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, WIDTH)
    value = tl.load(Source + row * WIDTH + columns).to(tl.float32)
    maximum = tl.max(tl.abs(value), axis=0)
    scale = tl.where(maximum == 0.0, 1.0, maximum * (1.0 / 127.0))
    ratio = tl.maximum(-127.0, tl.minimum(127.0, tl.div_rn(value, scale)))
    rounded = (ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
    tl.store(Codes + row * WIDTH + columns, rounded.to(tl.int8))
    tl.store(Scales + row, scale)


def encode_o_projection(source: torch.Tensor, *, num_warps: int = 4) -> QuantizedRows:
    """Encode contiguous Qwen3-30B O input, preserving the common zero-row scale."""
    if (source.ndim != 2 or source.shape[1] != 4096
            or source.dtype not in (torch.float16, torch.bfloat16)
            or not source.is_contiguous() or source.device.type != "cuda"):
        raise ValueError("BW1000 O input must be contiguous device FP16/BF16 [M,4096]")
    rows, width = source.shape
    codes = torch.empty((rows, width), dtype=torch.int8, device=source.device)
    scales = torch.empty(rows, dtype=torch.float32, device=source.device)
    if rows:
        _encode_o_projection[(rows,)](source, codes, scales, width,
                                      num_warps=num_warps, enable_fp_fusion=False)
    return QuantizedRows(codes, scales, width, 8)
