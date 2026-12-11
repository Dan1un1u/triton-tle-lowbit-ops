"""Stream fully visible historical KV for P800 chunked Prefill."""

import os

import torch
import triton
import triton.language as tl

from .kunlun_attention import _attention_tile
from .kunlun_causal import causal_tail_numerators, fixed_anchor_mass_is_safe
from .kunlun_merge import weighted_split_sum


@triton.jit
def _prefix_maximum(q, k, peaks, Q: tl.constexpr, PREFIX: tl.constexpr, WIDTH: tl.constexpr,
                    GROUP: tl.constexpr, SPLITS: tl.constexpr, SPAN: tl.constexpr,
                    BQ: tl.constexpr, BK: tl.constexpr):
    head, split = tl.program_id(1), tl.program_id(2)
    rows = tl.program_id(0) * BQ + tl.arange(0, BQ)
    columns, depth = tl.arange(0, BK), tl.arange(0, WIDTH)
    query = tl.load(q + (head * Q + rows[:, None]) * WIDTH + depth[None, :])
    start = (head // GROUP) * PREFIX + split * SPAN
    maximum = tl.full((BQ,), float("-inf"), tl.float32)
    for block in range(SPAN // BK):
        key_rows = start + block * BK + columns
        key = tl.load(k + key_rows[:, None] * WIDTH + depth[None, :])
        score = tl.dot(query, tl.trans(key), out_dtype=tl.float32)
        maximum = tl.maximum(maximum, tl.max(score, 1))
    tl.store(peaks + (head * SPLITS + split) * Q + rows, maximum)


@triton.jit
def _prefix_values(q, k, v, peaks, masses, partial,
                   Q: tl.constexpr, PREFIX: tl.constexpr, WIDTH: tl.constexpr,
                   GROUP: tl.constexpr, SPLITS: tl.constexpr, SPAN: tl.constexpr,
                   BQ: tl.constexpr, BK: tl.constexpr, WIDE_EXP: tl.constexpr, SHIFT: tl.constexpr):
    head, split = tl.program_id(1), tl.program_id(2)
    rows = tl.program_id(0) * BQ + tl.arange(0, BQ)
    columns, depth = tl.arange(0, BK), tl.arange(0, WIDTH)
    q_rows = head * Q + rows
    query = tl.load(q + q_rows[:, None] * WIDTH + depth[None, :])
    stat = (head * SPLITS + split) * Q + rows
    if not WIDE_EXP:
        peak = tl.load(peaks + stat)
    accum = tl.zeros((BQ, WIDTH), tl.float32)
    mass = tl.zeros((BQ,), tl.float32)
    start = (head // GROUP) * PREFIX + split * SPAN
    for block in range(SPAN // BK):
        key_rows = start + block * BK + columns
        key = tl.load(k + key_rows[:, None] * WIDTH + depth[None, :])
        if WIDE_EXP:
            score = tl.dot(query, tl.trans(key), out_dtype=tl.float32) - SHIFT
        else:
            # Seed the dot with the stable row shift. Subtracting it from
            # the returned tile inside the loop is incorrect on this backend.
            offset = tl.broadcast_to(-peak[:, None], (BQ, BK))
            score = tl.dot(query, tl.trans(key), offset, out_dtype=tl.float32)
        probability = tl.exp(score)
        value = tl.load(v + key_rows[:, None] * WIDTH + depth[None, :])
        accum = tl.dot(probability.to(value.dtype), value, accum, out_dtype=tl.float32)
        mass += tl.sum(probability, 1)
    tl.store(masses + stat, mass)
    tl.store(partial + (q_rows[:, None] * SPLITS + split) * WIDTH + depth[None, :], accum)


@triton.jit
def _prefix_shared_mass(q, k, v, masses, partial,
                        queries: tl.constexpr, prefix: tl.constexpr, splits: tl.constexpr,
                        span: tl.constexpr, shift: tl.constexpr):
    block_q: tl.constexpr = 128
    block_k: tl.constexpr = 512
    width: tl.constexpr = 128
    head, split = tl.program_id(1), tl.program_id(2)
    rows = tl.program_id(0) * block_q + tl.arange(0, block_q)
    channels = tl.arange(0, width)
    query_rows = head * queries + rows
    query = tl.load(q + query_rows[:, None] * width + channels[None, :])
    first = split * span
    base = (head // 8) * prefix * width
    keys = tl.make_block_ptr(k + base, (prefix, width), (width, 1), (first, 0),
                             (block_k, width), (1, 0))
    values = tl.make_block_ptr(v + base, (prefix, width), (width, 1), (first, 0),
                               (block_k, width), (1, 0))
    numerator = tl.zeros((block_q, width), tl.float32)
    denominator = tl.zeros((block_q, 16), tl.float32)
    ones = tl.full((block_k, 16), 1.0, tl.bfloat16)
    for _ in range(span // block_k):
        key = tl.load(keys)
        value = tl.load(values)
        keys = tl.advance(keys, (block_k, 0))
        values = tl.advance(values, (block_k, 0))
        score = tl.dot(query, tl.trans(key), out_dtype=tl.float32) - shift
        probability = tl.exp(score).to(tl.bfloat16)
        numerator = tl.dot(probability, value, numerator, out_dtype=tl.float32)
        # The same rounded probabilities contribute to PV and its normalizer.
        denominator = tl.dot(probability, ones, denominator, out_dtype=tl.float32)
    stats = (head * splits + split) * queries + rows
    tl.store(masses + stats[:, None] * 16 + tl.arange(0, 16)[None, :], denominator)
    tl.store(partial + (query_rows[:, None] * splits + split) * width + channels[None, :], numerator)


def stream_prefix(q, k, v, page_ids, out, scale, *, wide_exponent=False):
    """Compute the prefix and causal tail, then merge their statistics."""
    tokens, heads, width = q.codes.shape
    kv_heads, device = k.codes.size(2), q.codes.device
    keys = page_ids.numel() * k.codes.size(1)
    prefix = keys - tokens
    span, block_q, block_k, window = 4096, 64, 512, 512
    if (wide_exponent and prefix in (8192, 16384, 24576)
            and os.environ.get("FLAGOS_P800_PREFIX_SINGLE_SPAN") == "1"):
        span = prefix
    prefix_block_q = 128 if wide_exponent else block_q
    group = heads // kv_heads
    splits = prefix // span
    query = q.codes.transpose(0, 1)
    query_scale = q.scales.transpose(0, 1).contiguous()
    key_codes = k.codes.index_select(0, page_ids).reshape(keys, kv_heads, width).transpose(0, 1)
    value_codes = v.codes.index_select(0, page_ids).reshape(keys, kv_heads, width).transpose(0, 1)
    key_scale = k.scales.index_select(0, page_ids).reshape(keys, kv_heads).transpose(0, 1)
    value_scale = v.scales.index_select(0, page_ids).reshape(keys, kv_heads).transpose(0, 1)
    prefix_q = (query.float() * (query_scale[..., None] * scale)).half().contiguous()
    prefix_k = (key_codes[:, :prefix].float() * key_scale[:, :prefix, None]).half().contiguous()
    values = value_codes.float() * value_scale[..., None]
    folded_tail = os.environ.get("FLAGOS_P800_FOLDED_PREFILL") == "1"
    if folded_tail:
        tail_q = prefix_q
        tail_k = (key_codes[:, prefix:].float() * key_scale[:, prefix:, None]).half().contiguous()
        tail_block_q, tail_block_k = 128, 256
    else:
        tail_q = query.bfloat16().contiguous()
        tail_k = key_codes[:, prefix:].bfloat16().contiguous()
        tail_block_q, tail_block_k = block_q, block_k
    native_prefix = os.environ.get("FLAGOS_P800_NATIVE_PREFIX") == "1"
    if native_prefix:
        # The fully visible prefix needs both its normalized output and LSE
        # so it can participate in the causal tail's online merge.
        prefix_v = values[:, :prefix].half().contiguous()
        prefix_output, prefix_lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            prefix_q.unsqueeze(0), prefix_k.unsqueeze(0), prefix_v.unsqueeze(0),
            0.0, False, False, scale=1.0,
        )
        prefix_lse = prefix_lse[0, :, :tokens]
    else:
        prefix_peaks = torch.empty((heads, splits, tokens), device=device, dtype=torch.float32)
        prefix_masses = torch.empty_like(prefix_peaks)
        prefix_part = torch.empty((heads * tokens, splits, width), device=device, dtype=torch.float32)
        grid = (tokens // prefix_block_q, heads, splits)
        shift = 6.0
        mass_guard = wide_exponent and os.environ.get("FLAGOS_P800_PREFIX_MASS_GUARD") == "1"
        if mass_guard:
            prefix_v = values[:, :prefix].bfloat16().contiguous()
            trial_mass = prefix_masses
            if width == 128 and group == 8 and tokens % 128 == 0 and span % 512 == 0:
                packed_mass = torch.empty((*prefix_masses.shape, 16), device=device, dtype=torch.float32)
                _prefix_shared_mass[grid](prefix_q, prefix_k, prefix_v, packed_mass, prefix_part,
                                          tokens, prefix, splits, span, shift,
                                          exp_range="-72:48", isCloseMemoryAsync=True, num_stages=1)
                trial_mass = packed_mass[..., 0]
            else:
                _prefix_values[grid](prefix_q, prefix_k, prefix_v,
                                     prefix_peaks, prefix_masses, prefix_part, tokens, prefix, width,
                                     group, splits, span, prefix_block_q, block_k, True, shift,
                                     exp_range="-72:48")
            wide_exponent = fixed_anchor_mass_is_safe(trial_mass, prefix_v, span)
            if wide_exponent:
                prefix_masses = trial_mass
        if not (mass_guard and wide_exponent):
            _prefix_maximum[grid](prefix_q, prefix_k, prefix_peaks, tokens, prefix, width,
                                  group, splits, span, prefix_block_q, block_k)
        if wide_exponent and not mass_guard:
            # Keep every row maximum within the LUT domain with room for summing
            # a full span in FP32. Rows outside this range use the stable seed.
            wide_exponent = bool(((prefix_peaks >= -35.0) & (prefix_peaks <= 36.0)).all())
        if not wide_exponent:
            prefix_block_q = block_q
            grid = (tokens // prefix_block_q, heads, splits)
        if not (mass_guard and wide_exponent):
            prefix_v = values[:, :prefix].to(torch.bfloat16 if wide_exponent else torch.float16).contiguous()
            exp_options = {"exp_range": "-72:36"} if wide_exponent else {}
            _prefix_values[grid](prefix_q, prefix_k, prefix_v, prefix_peaks, prefix_masses, prefix_part,
                                 tokens, prefix, width, group, splits, span, prefix_block_q, block_k,
                                 wide_exponent, shift, **exp_options)

    if (not native_prefix and wide_exponent and folded_tail and splits == 1
            and (tokens, heads, kv_heads, width) == (8192, 32, 4, 128)):
        band_values = values[:, prefix:].bfloat16().contiguous()
        band_numerator, band_mass = causal_tail_numerators(tail_q, tail_k, band_values, shift)
        if fixed_anchor_mass_is_safe(band_mass, band_values, tokens):
            numerator = prefix_part[:, 0].reshape_as(band_numerator) + band_numerator
            denominator = prefix_masses[:, 0] + band_mass
            out.copy_((numerator / denominator[..., None].clamp_min(1e-20)).transpose(0, 1))
            return out

    tail_v = values[:, prefix:].half().contiguous()
    tail_scale = key_scale[:, prefix:].contiguous()
    positions = torch.arange(tokens, device=device, dtype=torch.int32)
    bias = torch.where(positions[None, :] <= positions[:, None], 0.0, -65504.0)
    tail_part = torch.empty((heads, tokens, width), device=device, dtype=torch.float32)
    tail_peaks = torch.empty((heads, tokens), device=device, dtype=torch.float32)
    tail_masses = torch.empty_like(tail_peaks)
    for first in range(0, tokens, window):
        end = first + window
        visible = triton.cdiv(end, tail_block_k)
        partial = torch.empty((heads * window, visible, width), device=device, dtype=torch.float32)
        peaks = torch.empty((heads, visible, window), device=device, dtype=torch.float32)
        masses = torch.empty_like(peaks)
        tile_scales = query_scale if folded_tail else query_scale[:, first:end].contiguous()
        _attention_tile[(window // tail_block_q, heads, visible)](
            tail_q[:, first:end].contiguous(), tail_k, tail_v, tile_scales,
            tail_scale, bias[first:end], partial, peaks, masses, window, tokens, width, group,
            visible, tail_block_q, tail_block_k, scale, SCALED_QK=folded_tail,
        )
        pivot = peaks.amax(dim=1, keepdim=True)
        weights = (peaks - pivot).exp()
        coefficients = weights.transpose(1, 2).contiguous().view(-1, visible)
        merged = weighted_split_sum(partial, coefficients)
        tail_part[:, first:end].copy_(merged.reshape(heads, window, width))
        tail_masses[:, first:end].copy_((masses * weights).sum(dim=1))
        tail_peaks[:, first:end].copy_(pivot.squeeze(1))

    if native_prefix:
        pivot = torch.maximum(prefix_lse, tail_peaks)
        prefix_mass = (prefix_lse - pivot).exp()
        prefix_numerator = prefix_output[0].float() * prefix_mass[..., None]
    elif splits == 1:
        if wide_exponent:
            pivot = tail_peaks.clamp_min(shift)
            prefix_weight = (shift - pivot).exp()
        else:
            prefix_peak = prefix_peaks[:, 0]
            pivot = torch.maximum(prefix_peak, tail_peaks)
            prefix_weight = (prefix_peak - pivot).exp()
        prefix_numerator = prefix_part[:, 0].reshape_as(tail_part) * prefix_weight[..., None]
        prefix_mass = prefix_masses[:, 0] * prefix_weight
    elif wide_exponent:
        pivot = tail_peaks.clamp_min(shift)
        prefix_weight = (shift - pivot).exp()
        prefix_numerator = prefix_part.sum(dim=1).reshape_as(tail_part) * prefix_weight[..., None]
        prefix_mass = prefix_masses.sum(dim=1) * prefix_weight
    else:
        pivot = torch.maximum(prefix_peaks.amax(dim=1), tail_peaks)
        prefix_weights = (prefix_peaks - pivot.unsqueeze(1)).exp()
        coefficients = prefix_weights.transpose(1, 2).contiguous().view(-1, splits)
        prefix_numerator = weighted_split_sum(prefix_part, coefficients).reshape_as(tail_part)
        prefix_mass = (prefix_masses * prefix_weights).sum(dim=1)
    tail_weights = (tail_peaks - pivot).exp()
    numerator = prefix_numerator + tail_part * tail_weights[..., None]
    denominator = prefix_mass + tail_masses * tail_weights
    out.copy_((numerator / denominator[..., None].clamp_min(1e-20)).transpose(0, 1))
    return out
