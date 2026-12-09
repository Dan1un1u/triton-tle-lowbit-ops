"""Group routed Prefill rows without changing BF16 rounding or INT8 scales."""
import torch
import triton
import triton.language as tl

from lowbit_ops.ops.swiglu.kernels import _swiglu_codes, _swiglu_values


@triton.jit
def _swiglu_prefill_rows(Preactivation, Codes, Scale, ROWS: tl.constexpr):
    token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    column = tl.arange(0, 256)
    base = Preactivation + token[:, None] * 1536 + column[None, :]
    part0 = _swiglu_values(base, True, 768)
    part1 = _swiglu_values(base + 256, True, 768)
    part2 = _swiglu_values(base + 512, True, 768)
    peak = tl.max(tl.maximum(tl.maximum(tl.abs(part0), tl.abs(part1)), tl.abs(part2)), axis=1)
    scale = peak * (1.0 / 127.0)
    dest = Codes + token[:, None] * 768 + column[None, :]
    tl.store(dest, _swiglu_codes(part0, scale[:, None]))
    tl.store(dest + 256, _swiglu_codes(part1, scale[:, None]))
    tl.store(dest + 512, _swiglu_codes(part2, scale[:, None]))
    tl.store(Scale + token, scale)


def prefill_swiglu_int8(preactivation):
    """Quantize BF16 SwiGLU outputs for the routed S5000 Prefill Down GEMM."""
    if (preactivation.shape != (65536, 1536) or preactivation.device.type != "musa"
            or preactivation.dtype != torch.bfloat16 or not preactivation.is_contiguous()):
        raise ValueError("Prefill SwiGLU expects contiguous BF16 [65536, 1536] on MUSA")
    rows_per_cta = 4
    codes = torch.empty((65536, 768), device=preactivation.device, dtype=torch.int8)
    scales = torch.empty(65536, device=preactivation.device, dtype=torch.float32)
    _swiglu_prefill_rows[(65536 // rows_per_cta,)](
        preactivation, codes, scales, rows_per_cta,
        num_warps=4, enable_fp_fusion=False,
    )
    return codes, scales



@triton.jit
def _swiglu_packed_gate(Preactivation, Codes, Scale):
    row = tl.program_id(0)
    col = tl.arange(0, 1024)
    valid = col < 768
    # Read the physical Gate/Up channel while writing a logical Down channel.
    packed_col = (col & ~31) | ((col & 3) << 3) | ((col >> 2) & 7)
    value = _swiglu_values(Preactivation + row * 1536 + packed_col, valid, 768)
    scale = tl.max(tl.abs(value), axis=0) * (1.0 / 127.0)
    tl.store(Codes + row * 768 + col, _swiglu_codes(value, scale), valid)
    tl.store(Scale + row, scale)


def packed_gate_swiglu_int8(preactivation):
    """Consume packed Gate/Up and write canonical INT8 activations for Down."""
    rows = preactivation.size(0)
    codes = torch.empty((rows, 768), device=preactivation.device, dtype=torch.int8)
    scales = torch.empty(rows, device=preactivation.device, dtype=torch.float32)
    if rows:
        _swiglu_packed_gate[(rows,)](preactivation, codes, scales, enable_fp_fusion=False)
    return codes, scales
