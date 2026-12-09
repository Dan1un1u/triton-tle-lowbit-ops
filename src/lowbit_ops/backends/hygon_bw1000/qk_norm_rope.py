"""Apply the Qwen3 head normalization and rotary transform in one launch."""

import torch
import triton
import triton.language as tl
from lowbit_ops.ops.attention.cache import _round_and_clamp
from lowbit_ops.quantization.tensors import QuantizedRows


@triton.jit
def _normalize_and_rotate(
    QKV, QueryWeight, KeyWeight, Positions, CosSin, Query, Key, QCodes, QScales,
    ROW_STRIDE: tl.constexpr, HEAD_TILE: tl.constexpr,
    QUERY_EPS: tl.constexpr, KEY_EPS: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
    ENCODE_QUERY: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1) * HEAD_TILE + tl.arange(0, HEAD_TILE)
    col = tl.arange(0, 64)
    offset = token * ROW_STRIDE + head[:, None] * 128 + col[None, :]
    mask = head[:, None] < 36
    low = tl.load(QKV + offset, mask, 0).to(tl.float32)
    high = tl.load(QKV + offset + 64, mask, 0).to(tl.float32)
    query_head = head < 32
    eps = tl.where(query_head, QUERY_EPS, KEY_EPS)
    mean_square = (tl.sum(low * low, 1) + tl.sum(high * high, 1)) * (1.0 / 128.0)
    inv_rms = tl.rsqrt(mean_square + eps)
    lo_weight = tl.where(query_head[:, None], tl.load(QueryWeight + col)[None, :],
                         tl.load(KeyWeight + col)[None, :]).to(tl.float32)
    hi_weight = tl.where(query_head[:, None], tl.load(QueryWeight + col + 64)[None, :],
                         tl.load(KeyWeight + col + 64)[None, :]).to(tl.float32)
    # The unit vector and the weighted norm are both written as BF16 in
    # the original path. Preserve both rounding points before applying RoPE.
    lo_norm = (low * inv_rms[:, None]).to(tl.bfloat16).to(tl.float32)
    hi_norm = (high * inv_rms[:, None]).to(tl.bfloat16).to(tl.float32)
    lo_norm = (lo_norm * lo_weight).to(tl.bfloat16).to(tl.float32)
    hi_norm = (hi_norm * hi_weight).to(tl.bfloat16).to(tl.float32)
    position = tl.load(Positions + token).to(tl.int32)
    cos = tl.load(CosSin + position * 128 + col).to(tl.float32)
    sin = tl.load(CosSin + position * 128 + col + 64).to(tl.float32)
    left_cos = lo_norm * cos[None, :]
    right_cos = hi_norm * cos[None, :]
    left_sin = lo_norm * sin[None, :]
    right_sin = hi_norm * sin[None, :]
    if ROUND_PRODUCTS:
        left_cos = left_cos.to(tl.bfloat16).to(tl.float32)
        right_cos = right_cos.to(tl.bfloat16).to(tl.float32)
        left_sin = left_sin.to(tl.bfloat16).to(tl.float32)
        right_sin = right_sin.to(tl.bfloat16).to(tl.float32)
    low_rotated = (left_cos - right_sin).to(tl.bfloat16)
    high_rotated = (right_cos + left_sin).to(tl.bfloat16)
    q_index = (token * 32 + head[:, None]) * 128 + col[None, :]
    k_index = (token * 4 + head[:, None] - 32) * 128 + col[None, :]
    k_mask = mask & ~query_head[:, None]
    tl.store(Query + q_index, low_rotated, query_head[:, None])
    tl.store(Query + q_index + 64, high_rotated, query_head[:, None])
    tl.store(Key + k_index, low_rotated, k_mask)
    tl.store(Key + k_index + 64, high_rotated, k_mask)
    if ENCODE_QUERY:
        left = low_rotated.to(tl.float32)
        right = high_rotated.to(tl.float32)
        peak = tl.max(tl.maximum(tl.abs(left), tl.abs(right)), 1)
        scale = tl.where(peak > 0.0, peak * (1.0 / 127.0), 1.0)
        quant_left = _round_and_clamp(left, scale[:, None], 127.0)
        quant_right = _round_and_clamp(right, scale[:, None], 127.0)
        tl.store(QCodes + q_index, quant_left, query_head[:, None])
        tl.store(QCodes + q_index + 64, quant_right, query_head[:, None])
        tl.store(QScales + token * 32 + head, scale, query_head)


def normalize_and_rotate_qk(
    qkv, query_weight, key_weight, positions, cos_sin, query_eps, key_eps,
    *, head_tile=None, num_warps=None, round_products=True, out=None, encode_query=False,
):
    """Return BF16 Q/K and optionally the matching INT8 query encoding."""
    if (
        qkv.ndim != 2 or qkv.shape[1] != 5120 or qkv.stride(1) != 1
        or qkv.dtype != torch.bfloat16 or qkv.device.type != "cuda"
        or any(w.shape != (128,) or not w.is_contiguous() or w.dtype != qkv.dtype
               or w.device != qkv.device for w in (query_weight, key_weight))
        or positions.shape != (qkv.shape[0],) or not positions.is_contiguous()
        or positions.dtype not in (torch.int64, torch.int32) or positions.device != qkv.device
        or cos_sin.ndim != 2 or cos_sin.shape[1] != 128 or not cos_sin.is_contiguous()
        or cos_sin.device != qkv.device or cos_sin.dtype != qkv.dtype
    ):
        raise ValueError("BW1000 fused QK expects BF16 Qwen3 TP1 and a BF16 NeoX RoPE cache")
    tokens = qkv.shape[0]
    shapes = ((tokens, 4096), (tokens, 512))
    if out is None:
        out = tuple(torch.empty(shape, dtype=qkv.dtype, device=qkv.device) for shape in shapes)
    elif len(out) != 2 or any(
        x.shape != shape or x.dtype != qkv.dtype or x.device != qkv.device or not x.is_contiguous()
        for x, shape in zip(out, shapes)
    ):
        raise ValueError("BW1000 fused QK needs contiguous BF16 Q and K outputs")
    encoding = None
    if encode_query:
        codes = torch.empty((tokens, 32, 128), dtype=torch.int8, device=qkv.device)
        scales = torch.empty((tokens, 32), dtype=torch.float32, device=qkv.device)
        encoding = QuantizedRows(codes, scales, 128, 8)
    else:
        codes, scales = out
    if tokens:
        head_tile = head_tile or (1 if tokens == 1 else 4)
        num_warps = num_warps or (1 if tokens == 1 else 4)
        _normalize_and_rotate[(tokens, triton.cdiv(36, head_tile))](
            qkv, query_weight, key_weight, positions, cos_sin, *out, codes, scales,
            qkv.stride(0), head_tile, query_eps, key_eps, round_products, encode_query,
            num_warps=num_warps, enable_fp_fusion=False,
        )
    return (*out, encoding) if encode_query else out
