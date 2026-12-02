"""Fuse residual add and token quantization at the deployed BF16 prefill boundary."""
import torch
import triton
import triton.language as tl

from qkv_rmsnorm_quant_row_tle import _encode_with_max, _total, _weighted


@triton.jit
def residual_rmsnorm_q8_stride(x, residual, gamma, codes, scales, next_residual,
                                ROWS_PER_PROGRAM: tl.constexpr):
    start = tl.program_id(0) * ROWS_PER_PROGRAM
    col = tl.arange(0, 2048)
    weight = tl.load(gamma + col).to(tl.float32)
    for index in range(ROWS_PER_PROGRAM):
        row = start + index
        offset = row * 2048 + col
        total, rounded = _total(x, residual, offset, False)
        tl.store(next_residual + offset, rounded)
        inv_rms = tl.rsqrt(tl.sum(total * total, axis=0) * (1.0 / 2048.0) + 1e-6)
        value = _weighted(total, weight, inv_rms)
        maximum = tl.max(tl.abs(value), axis=0)
        tl.store(codes + offset, _encode_with_max(value, maximum))
        tl.store(scales + row, maximum * (1.0 / 127.0))


def rmsnorm_quant(x, residual, gamma, rows_per_program):
    assert x.ndim == 2 and x.shape[1] == 2048 and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert residual.shape == x.shape and residual.dtype == x.dtype and residual.is_contiguous()
    assert gamma.shape == (2048,) and gamma.dtype == x.dtype and gamma.is_contiguous()
    assert x.device == residual.device == gamma.device and x.device.type == "npu"
    rows = x.shape[0]
    assert rows == 32768 and rows_per_program in (1, 8, 32)
    codes = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    scales = torch.empty(rows, dtype=torch.float32, device=x.device)
    next_residual = torch.empty_like(x)
    residual_rmsnorm_q8_stride[(rows // rows_per_program,)](
        x, residual, gamma, codes, scales, next_residual, rows_per_program,
        num_warps=4, multibuffer=False, enable_fp_fusion=False,
    )
    return codes, scales, next_residual
