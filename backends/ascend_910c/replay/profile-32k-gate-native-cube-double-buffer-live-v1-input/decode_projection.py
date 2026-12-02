"""BF16 activation tails for the 910C single-token projection shapes."""
import torch
import torch_npu
import triton
import triton.language as tl


WIDTH = 2048
EPS = 1e-6


@triton.jit
def _symmetric_codes(values):
    maximum = tl.max(tl.abs(values), axis=0)
    scale = maximum * (1.0 / 127.0)
    safe_scale = tl.where(scale == 0, 1.0, scale)
    scaled = values / safe_scale
    lower = tl.floor(scaled)
    fraction = scaled - lower
    round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    codes = tl.maximum(-127.0, tl.minimum(127.0, lower + round_up.to(tl.float32)))
    return codes.to(tl.int8), scale


@triton.jit
def _decode_quant(x, code, scale, D: tl.constexpr):
    lane = tl.arange(0, D)
    values = tl.load(x + lane).to(tl.float32)
    q, s = _symmetric_codes(values)
    tl.store(code + lane, q)
    tl.store(scale, s)


@triton.jit
def _decode_add_norm_quant(x, residual, gamma, code, scale, residual_out,
                           EPSILON: tl.constexpr, D: tl.constexpr):
    lane = tl.arange(0, D)
    value = tl.load(x + lane).to(tl.float32) + tl.load(residual + lane).to(tl.float32)
    updated = value.to(tl.bfloat16)
    tl.store(residual_out + lane, updated)
    value = updated.to(tl.float32)
    variance = tl.sum(value * value, axis=0) * (1.0 / D)
    weight = tl.load(gamma + lane).to(tl.float32)
    norm_before_weight = (value * tl.rsqrt(variance + EPSILON)).to(tl.bfloat16)
    norm = (norm_before_weight.to(tl.float32) * weight).to(tl.bfloat16)
    q, s = _symmetric_codes(norm.to(tl.float32))
    tl.store(code + lane, q)
    tl.store(scale, s)


def fast_quant(x):
    codes = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((1,), dtype=torch.float32, device=x.device)
    _decode_quant[(1,)](x, codes, scale, WIDTH, num_warps=4, multibuffer=False, enable_fp_fusion=False)
    return codes, scale


def fast_add_norm_quant(x, residual, gamma, epsilon=EPS):
    codes = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((1,), dtype=torch.float32, device=x.device)
    updated = torch.empty_like(residual)
    _decode_add_norm_quant[(1,)](x, residual, gamma, codes, scale, updated, epsilon, WIDTH,
                               num_warps=4, multibuffer=False, enable_fp_fusion=False)
    return codes, scale, updated


def stock_add_norm_quant(x, residual, gamma, epsilon=EPS):
    norm, _, updated = torch.ops._C_ascend.npu_add_rms_norm_bias(x, residual, gamma, None, epsilon)
    codes, scale = torch_npu.npu_dynamic_quant(norm)
    return codes, scale, updated


def cann_add_norm_quant(x, residual, gamma, epsilon=EPS):
    result = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
        x, residual, gamma, epsilon=epsilon, output_mask=[True, False]
    )
    return result[0], result[3], result[2]
