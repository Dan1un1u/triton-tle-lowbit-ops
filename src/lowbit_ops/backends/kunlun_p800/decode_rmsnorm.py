"""One-token Qwen3 residual RMSNorm and INT8 row quantization on XPU3."""

import os

import torch
import triton
import triton.language as tl

from portable.rmsnorm import _bf16_rne_bits, _norm_pack_word, _unpack_bf16_word
from triton.experimental import tle

from . import decode_norm_split16_payload


@triton.jit
def _rmsnorm_decode_packed(x, residual, gamma, normed, next_residual, codes, scale,
                           EPS: tl.constexpr, ADD_RESIDUAL: tl.constexpr, QUANTIZE: tl.constexpr):
    word = tl.arange(0, 1024)
    lo, hi = _unpack_bf16_word(tl.load(x.to(tl.pointer_type(tl.uint32)) + word))
    if ADD_RESIDUAL:
        rlo, rhi = _unpack_bf16_word(tl.load(residual.to(tl.pointer_type(tl.uint32)) + word))
        lo = lo + rlo
        hi = hi + rhi
        tl.store(next_residual.to(tl.pointer_type(tl.uint32)) + word, _norm_pack_word(lo, hi))
    sum_squares = tl.sum(lo * lo + hi * hi, 0)
    inv_rms = tl.rsqrt(sum_squares * (1.0 / 2048) + EPS)
    wlo, whi = _unpack_bf16_word(tl.load(gamma.to(tl.pointer_type(tl.uint32)) + word))
    ulo = _bf16_rne_bits(lo * inv_rms).to(tl.float32, bitcast=True)
    uhi = _bf16_rne_bits(hi * inv_rms).to(tl.float32, bitcast=True)
    n = _norm_pack_word(ulo * wlo, uhi * whi)
    tl.store(normed.to(tl.pointer_type(tl.uint32)) + word, n)
    if QUANTIZE:
        absolute = n & 0x7FFF7FFF
        peak_bits = tl.max(tl.maximum((absolute & 0xFFFF).to(tl.int32),
                                      (absolute >> 16).to(tl.int32)), 0)
        peak = (peak_bits << 16).to(tl.float32, bitcast=True)
        inv = 127.0 / tl.where(peak > 0.0, peak, 1.0)
        nlo, nhi = _unpack_bf16_word(n)
        low = tl.maximum(-127.0, tl.minimum(127.0, nlo * inv))
        high = tl.maximum(-127.0, tl.minimum(127.0, nhi * inv))
        lc = ((low + 12582912.0).to(tl.uint32, bitcast=True) - 0x4B400000) & 0xFF
        hc = ((high + 12582912.0).to(tl.uint32, bitcast=True) - 0x4B400000) & 0xFF
        tl.store(codes.to(tl.pointer_type(tl.uint16)) + word, (lc | (hc << 8)).to(tl.uint16))
        tl.store(scale, peak * (1.0 / 127.0))



@triton.jit
def _rmsnorm_decode_split(x, residual, gamma, normed, next_residual, codes, scale,
                         EPS: tl.constexpr, ADD_RESIDUAL: tl.constexpr, QUANTIZE: tl.constexpr):
    tl.static_assert(QUANTIZE)
    source_residual = residual if ADD_RESIDUAL else x
    output_residual = next_residual if ADD_RESIDUAL else normed
    tle.raw.call(decode_norm_split16_payload.decode_norm_split16, (
        x, source_residual, gamma, normed, output_residual, codes, scale, scale,
        tl.full((), EPS, tl.float32), tl.full((), ADD_RESIDUAL, tl.int32), tl.full((), 0, tl.int32),
    ))


def try_decode_rmsnorm_int8(value, residual, gamma, eps):
    """Use packed BF16 reads and writes for one contiguous hidden row."""
    if value.shape != (1, 2048) or value.device.type != "cuda" or gamma.shape != (2048,):
        return None
    if residual is not None and residual.shape != value.shape:
        return None
    inputs = (value, gamma) if residual is None else (value, gamma, residual)
    if any(t.dtype != torch.bfloat16 or t.device != value.device
           or not t.is_contiguous() or t.data_ptr() % 4 for t in inputs):
        return None

    normalized = torch.empty_like(value)
    next_residual = torch.empty_like(value) if residual is not None else None
    codes = torch.empty_like(value, dtype=torch.int8)
    scales = torch.empty((1,), device=value.device, dtype=torch.float32)
    use_split = os.environ.get("FLAGOS_P800_DECODE_SPLIT_NORM") == "1" and all(
        t.data_ptr() % 64 == 0 for t in inputs
    )
    kernel = _rmsnorm_decode_split if use_split else _rmsnorm_decode_packed
    kernel[(1,)](
        value, residual, gamma, normalized, next_residual, codes, scales,
        eps, residual is not None, True,
        num_warps=4, enable_fp_fusion=False, per_op_decision=False,
    )
    return normalized, next_residual, (codes, scales)
