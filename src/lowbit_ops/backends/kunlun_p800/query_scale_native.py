"""Use native vector gathers to prepare exact FP32 head-major Prefill scales."""
import torch
import triton
import triton.language as tl
from triton.experimental import tle


from . import query_scale_native_payload


@triton.jit
def _raw_qscale(source, target, FACTOR: tl.constexpr, TOKENS: tl.constexpr, GROUPS: tl.constexpr):
    tle.raw.call(query_scale_native_payload.prepare_qscale_head_major, (
        source, target, tl.full((), FACTOR, tl.float32), tl.program_id(0),
        tl.full((), TOKENS, tl.int32), tl.full((), GROUPS, tl.int32),
    ))


@triton.jit
def _scale_by_head(source, target, FACTOR: tl.constexpr, TOKENS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.program_id(1)
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(source + token * 32 + head, token < TOKENS, other=0)
    tl.store(target + head * TOKENS + token, v * FACTOR, token < TOKENS)


@triton.jit
def _scale_block_ptr(source, target, FACTOR: tl.constexpr, TOKENS: tl.constexpr, BLOCK: tl.constexpr):
    head = tl.program_id(1)
    token = tl.program_id(0) * BLOCK
    x = tl.make_block_ptr(source + head, (TOKENS,), (32,), (token,), (BLOCK,), (0,))
    y = tl.make_block_ptr(target + head * TOKENS, (TOKENS,), (1,), (token,), (BLOCK,), (0,))
    v = tl.load(x, boundary_check=(0,), padding_option="zero")
    tl.store(y, v * FACTOR, boundary_check=(0,))


def prepare_query_scale_native(scales, factor, groups=32):
    tokens, heads = scales.shape
    if heads != 32 or tokens % 16 or scales.dtype != torch.float32 or not scales.is_contiguous():
        raise ValueError("Expected contiguous FP32 token-by-32-head query scales")
    out = torch.empty((heads, tokens), device=scales.device, dtype=scales.dtype)
    _raw_qscale[(triton.cdiv(tokens // 16, groups),)](scales, out, factor, tokens, groups,
                                                    enable_fp_fusion=False)
    return out


def prepare_query_scale_by_head(scales, factor, block=256, use_block_ptr=False):
    tokens, heads = scales.shape
    out = torch.empty((heads, tokens), device=scales.device, dtype=scales.dtype)
    kernel = _scale_block_ptr if use_block_ptr else _scale_by_head
    kernel[(triton.cdiv(tokens, block), heads)](scales, out, factor, tokens, block,
                                                 enable_fp_fusion=False)
    return out
