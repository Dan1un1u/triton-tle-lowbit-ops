"""Keep the BF16 cast contract in a one-dimensional per-row vector kernel."""
import torch
import triton
import triton.language as tl


@triton.jit
def _total(x, residual, offset, ROUND_ADD: tl.constexpr):
    total = tl.load(x + offset).to(tl.float32) + tl.load(residual + offset).to(tl.float32)
    rounded = total.to(tl.bfloat16)
    return rounded.to(tl.float32) if ROUND_ADD else total, rounded


@triton.jit
def _weighted(total, weight, inv_rms):
    unit = (total * inv_rms).to(tl.bfloat16).to(tl.float32)
    return (unit * weight).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _encode_with_max(value, maximum):
    inv_scale = 127.0 / tl.where(maximum > 0.0, maximum, 1.0)
    ratio = tl.maximum(-127.0, tl.minimum(127.0, value * inv_scale))
    rounded = (ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
    return rounded.to(tl.int8)


@triton.jit
def residual_rmsnorm_q8_row(x, residual, gamma, codes, scales, next_residual,
                             COLS: tl.constexpr, ROUND_ADD: tl.constexpr):
    row = tl.program_id(0)
    row_start = row * 2048
    col = tl.arange(0, COLS)
    if COLS == 2048:
        offset = row_start + col
        total, rounded = _total(x, residual, offset, ROUND_ADD)
        tl.store(next_residual + offset, rounded)
        inv_rms = tl.rsqrt(tl.sum(total * total, axis=0) * (1.0 / 2048.0) + 1e-6)
        value = _weighted(total, tl.load(gamma + col).to(tl.float32), inv_rms)
        maximum = tl.max(tl.abs(value), axis=0)
        tl.store(codes + offset, _encode_with_max(value, maximum))
    else:
        # A contiguous stripe limits the compiler's live vector scratch footprint.
        sum_sq = 0.0
        for start in range(0, 2048, COLS):
            offset = row_start + start + col
            total, rounded = _total(x, residual, offset, ROUND_ADD)
            tl.store(next_residual + offset, rounded)
            sum_sq += tl.sum(total * total, axis=0)
        inv_rms = tl.rsqrt(sum_sq * (1.0 / 2048.0) + 1e-6)
        maximum = 0.0
        for start in range(0, 2048, COLS):
            total, _ = _total(x, residual, row_start + start + col, ROUND_ADD)
            value = _weighted(total, tl.load(gamma + start + col).to(tl.float32), inv_rms)
            maximum = tl.maximum(maximum, tl.max(tl.abs(value), axis=0))
        for start in range(0, 2048, COLS):
            offset = row_start + start + col
            total, _ = _total(x, residual, offset, ROUND_ADD)
            value = _weighted(total, tl.load(gamma + start + col).to(tl.float32), inv_rms)
            tl.store(codes + offset, _encode_with_max(value, maximum))
    tl.store(scales + row, maximum * (1.0 / 127.0))


def rmsnorm_quant(x, residual, gamma, tile_columns):
    assert x.ndim == 2 and x.shape[1] == 2048 and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert residual.shape == x.shape and residual.dtype == x.dtype and residual.is_contiguous()
    assert gamma.shape == (2048,) and gamma.dtype == x.dtype and gamma.is_contiguous()
    assert x.device == residual.device == gamma.device and x.device.type == "npu"
    rows = x.shape[0]
    assert rows in (1, 16384) and tile_columns in (256, 2048)
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    s = torch.empty(rows, dtype=torch.float32, device=x.device)
    r = torch.empty_like(x)
    residual_rmsnorm_q8_row[(rows,)](
        x, residual, gamma, q, s, r, tile_columns, rows == 1, num_warps=4,
        multibuffer=False, enable_fp_fusion=False,
    )
    return q, s, r
