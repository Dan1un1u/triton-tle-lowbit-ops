"""Split the shared paged W8A8 Attention into rectangular XPU tiles."""

import os

import torch
import triton
import triton.language as tl

from portable.int8_dot import expanded_int8_dot

from .kunlun_causal import causal_tail_numerators, fixed_anchor_mass_is_safe
from .kunlun_merge import weighted_split_sum
from .tensors import contiguous_paged_scales


@triton.jit
def _attention_tile(q, k, v, qs, ks, bias, partial, maximum, total,
                    Q: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                    HEAD_GROUP: tl.constexpr, SPLITS: tl.constexpr,
                    BQ: tl.constexpr, BK: tl.constexpr, SCALE: tl.constexpr,
                    KV_ROW_HEADS: tl.constexpr = 1, SCALED_QK: tl.constexpr = False):
    head = tl.program_id(1)
    kv_head = head // HEAD_GROUP
    split = tl.program_id(2)
    qr = tl.program_id(0) * BQ + tl.arange(0, BQ)
    kr = split * BK + tl.arange(0, BK)
    d = tl.arange(0, D)
    q_row = head * Q + qr
    if KV_ROW_HEADS == 1:
        k_row = kv_head * K + kr
    else:
        k_row = kr * KV_ROW_HEADS + kv_head
    query = tl.load(q + q_row[:, None] * D + d[None, :])
    key = tl.load(k + k_row[:, None] * D + d[None, :])
    if SCALED_QK:
        score = tl.dot(query, tl.trans(key), out_dtype=tl.float32)
    else:
        q_step = tl.load(qs + q_row)
        k_step = tl.load(ks + k_row)
        if query.dtype == tl.bfloat16:
            dot = tl.dot(query, tl.trans(key), out_dtype=tl.float32)
        else:
            dot = expanded_int8_dot(query, tl.trans(key))
        score = dot * q_step[:, None] * (k_step[None, :] * SCALE)
    score += tl.load(bias + qr[:, None] * K + kr[None, :])
    peak = tl.max(score, 1)
    weight = tl.exp(score - peak[:, None])
    value = tl.load(v + k_row[:, None] * D + d[None, :])
    accum = tl.dot(weight.to(tl.float16), value, out_dtype=tl.float32)
    stat_row = (head * SPLITS + split) * Q + qr
    tl.store(maximum + stat_row, peak)
    tl.store(total + stat_row, tl.sum(weight, 1))
    product_row = q_row * SPLITS + split
    tl.store(partial + product_row[:, None] * D + d[None, :], accum)


@triton.jit
def _split_weights(maximum, total, coefficients, Q: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    split = tl.arange(0, SPLITS)
    stats = (row // Q * SPLITS + split) * Q + row % Q
    peak = tl.load(maximum + stats)
    mass = tl.load(total + stats)
    weight = tl.exp(peak - tl.max(peak, 0))
    tl.store(coefficients + row * SPLITS + split, weight / tl.maximum(tl.sum(weight * mass, 0), 1.0))


def paged_attention(q, k, v, table, lengths, *, queries, keys, causal, softmax_scale, output_dtype, out,
                    query_fp16=None):
    """Stage packed pages, compute split QK/PV, then merge online statistics."""
    tokens, heads, width = q.codes.shape
    pages, page_size, kv_heads, _ = k.codes.shape
    device = q.codes.device
    if out is None:
        out = torch.empty((tokens, heads, width), dtype=output_dtype, device=device)
    elif (out.shape != (tokens, heads, width) or out.dtype != output_dtype or out.device != device
          or not out.is_contiguous()):
        raise ValueError("out must match the requested shape, dtype and device")
    if not tokens:
        return out
    if tokens > queries:
        raise ValueError("single-request XPU Attention requires the actual query token bound")

    decode = tokens == 1
    wide_prefill = tokens >= 64 and keys >= 512
    block_q, block_k = (64, 512) if wide_prefill else (32, 128)
    folded_prefill = (
        causal and (tokens, keys, heads, kv_heads, width, page_size) == (8192, 8192, 32, 4, 128, 128)
        and os.environ.get("FLAGOS_P800_FOLDED_PREFILL") == "1"
    )
    if folded_prefill:
        block_q, block_k = 128, 256
    narrow_decode = decode and (heads, kv_heads, width, page_size) == (32, 4, 128, 128)
    if narrow_decode:
        block_q = 8
    scale = width ** -0.5 if softmax_scale is None else softmax_scale
    page_count = triton.cdiv(keys, page_size)
    page_ids = table[0, :page_count]
    if (narrow_decode and page_count <= pages <= page_count * 9 // 8 and
            os.environ.get("FLAGOS_P800_DECODE_LAYOUT") == "physical" and
            q.codes.is_contiguous() and q.scales.is_contiguous() and
            not (k.page_head_major or k.page_transposed or v.page_head_major or v.page_transposed)):
        from .kunlun_decode import physical_decode

        return physical_decode(q, k, v, page_ids, lengths, scale, out)
    k, v = contiguous_paged_scales(k), contiguous_paged_scales(v)
    if causal and (tokens, heads, kv_heads, width, page_size) == (8192, 32, 4, 128, 128):
        stream_mode = os.environ.get("FLAGOS_P800_STREAM_PREFIX")
        inplace = stream_mode == "inplace" or (stream_mode is None and not folded_prefill)
        if (inplace and queries == tokens and keys in (8192, 16384, 24576, 32768)
                and not torch.cuda.is_current_stream_capturing()
                and bool((lengths[0] == keys) & ((page_ids >= 0) & (page_ids < pages)).all())):
            from .kunlun_inplace import inplace_paged_prefill

            prepared = {} if query_fp16 is None else {"query_fp16": query_fp16}
            if inplace_paged_prefill(q, k, v, page_ids.long(), out, scale, **prepared):
                return out
        wide_exponent = stream_mode == "wide" and keys in (16384, 24576, 32768)
        seeded = stream_mode == "1" and keys == 32768
        if ((wide_exponent or seeded) and not torch.cuda.is_current_stream_capturing()
                and bool((lengths[0] == keys) & ((page_ids >= 0) & (page_ids < pages)).all())):
            from .kunlun_prefill import stream_prefix

            return stream_prefix(q, k, v, page_ids.long(), out, scale, wide_exponent=wide_exponent)

    splits = triton.cdiv(page_count * page_size, block_k)
    if not (wide_prefill or narrow_decode):
        splits = triton.next_power_of_2(splits)
    capacity = splits * block_k
    safe_ids = page_ids.clamp(0, pages - 1).long()
    pad_k = capacity - page_count * page_size
    interleaved = (narrow_decode and not pad_k and
                   os.environ.get("FLAGOS_P800_DECODE_LAYOUT") in ("interleaved", "physical"))
    packed_k = k.codes.index_select(0, safe_ids).reshape(-1, kv_heads, width)
    packed_v = v.codes.index_select(0, safe_ids).reshape(-1, kv_heads, width)
    key_scale = k.scales.index_select(0, safe_ids).reshape(-1, kv_heads)
    value_scale = v.scales.index_select(0, safe_ids).reshape(-1, kv_heads)
    if (folded_prefill and not torch.cuda.is_current_stream_capturing()
            and bool((lengths[0] == keys) & ((page_ids >= 0) & (page_ids < pages)).all())):
        q_step = q.scales.transpose(0, 1) * scale
        query = (q.codes.transpose(0, 1).float() * q_step[..., None]).half().contiguous()
        key = (packed_k.float() * key_scale[..., None]).transpose(0, 1).half().contiguous()
        value = (packed_v.float() * value_scale[..., None]).transpose(0, 1).bfloat16().contiguous()
        numerator, mass = causal_tail_numerators(query, key, value, 6.0)
        if fixed_anchor_mass_is_safe(mass, value, tokens):
            out.copy_((numerator / mass[..., None].clamp_min(1e-20)).transpose(0, 1))
            return out

    if interleaved:
        # Expand V while the gathered rows are still contiguous.
        v16 = (packed_v.float() * value_scale[..., None]).half()
    else:
        packed_k = packed_k.transpose(0, 1)
        packed_v = packed_v.transpose(0, 1)
        key_scale = key_scale.transpose(0, 1)
        value_scale = value_scale.transpose(0, 1)
        v16 = (packed_v.float() * value_scale[..., None]).half()
        packed_k = torch.nn.functional.pad(packed_k, (0, 0, 0, pad_k)).contiguous()
        v16 = torch.nn.functional.pad(v16, (0, 0, 0, pad_k)).contiguous()
        key_scale = torch.nn.functional.pad(key_scale, (0, pad_k)).contiguous()
        if folded_prefill:
            packed_k = (packed_k.float() * key_scale[..., None]).half()
        elif wide_prefill:
            # Expand a cache row once before reusing it across query tiles.
            packed_k = packed_k.bfloat16()
    key_positions = torch.arange(capacity, device=device, dtype=torch.int32)
    valid_pages = ((page_ids >= 0) & (page_ids < pages)).repeat_interleave(page_size)
    valid_pages = torch.nn.functional.pad(valid_pages, (0, pad_k), value=False)
    valid_keys = valid_pages & (key_positions < lengths[0]) & (key_positions < keys)

    group = heads // kv_heads
    if decode:
        query = q.codes.reshape(kv_heads, group, width)
        q_step = q.scales.reshape(kv_heads, group)
        inner_heads = kv_heads
        width_q = group
        head_group = 1
        bias = torch.where(valid_keys, 0.0, -65504.0).repeat(block_q, 1)
    else:
        query = q.codes.transpose(0, 1)
        q_step = q.scales.transpose(0, 1)
        if folded_prefill:
            query = (query.float() * (q_step[..., None] * scale)).half().contiguous()
        inner_heads = heads
        width_q = tokens
        head_group = group

    # Limit the temporary split numerators for long Prefill without changing
    # the paging contract or keeping another KV copy across layers.
    max_rows = max(block_q, 512 * 1024 * 1024 // (inner_heads * splits * width * 4))
    window = max(block_q, max_rows // block_q * block_q)
    for first in range(0, width_q, window):
        count = min(window, width_q - first)
        padded_q = triton.cdiv(count, block_q) * block_q
        query_tile = torch.nn.functional.pad(query[:, first:first + count], (0, 0, 0, padded_q - count)).contiguous()
        if wide_prefill and not folded_prefill:
            query_tile = query_tile.bfloat16()
        scale_tile = torch.nn.functional.pad(q_step[:, first:first + count], (0, padded_q - count)).contiguous()
        if not decode:
            query_positions = lengths[0] - tokens + torch.arange(first, first + padded_q, device=device)
            active = valid_keys[None, :]
            if causal:
                active = active & (key_positions[None, :] <= query_positions[:, None])
            else:
                active = active.expand(padded_q, -1)
            bias = torch.where(active, 0.0, -65504.0).contiguous()
        tile_splits = splits
        if wide_prefill and causal:
            # Use the host-side sequence bound to omit tiles invisible to every
            # query in this window. The device mask still covers the boundary.
            visible = min(keys, max(block_k, keys - tokens + first + padded_q))
            tile_splits = triton.cdiv(visible, block_k)
        rows = inner_heads * padded_q
        partial = torch.empty((rows, tile_splits, width), device=device, dtype=torch.float32)
        peak = torch.empty((rows, tile_splits), device=device, dtype=torch.float32)
        mass = torch.empty_like(peak)
        _attention_tile[(padded_q // block_q, inner_heads, tile_splits)](
            query_tile, packed_k, v16, scale_tile, key_scale, bias, partial, peak, mass,
            padded_q, capacity, width, head_group, tile_splits, block_q, block_k, scale,
            KV_ROW_HEADS=kv_heads if interleaved else 1, SCALED_QK=folded_prefill,
        )
        if tile_splits == 1:
            merged = partial[:, 0, :] / mass
        else:
            if wide_prefill or narrow_decode:
                # Reduce all rows in a window together. The kernel writes
                # maxima and masses in head, split, query order.
                maxima = peak.view(inner_heads, tile_splits, padded_q).transpose(1, 2)
                masses = mass.view(inner_heads, tile_splits, padded_q).transpose(1, 2)
                weight = (maxima - maxima.amax(dim=-1, keepdim=True)).exp()
                denominator = (weight * masses).sum(dim=-1, keepdim=True).clamp_min(1.0)
                coefficients = (weight / denominator).contiguous().view(rows, tile_splits)
            else:
                coefficients = torch.empty_like(peak)
                _split_weights[(rows,)](peak, mass, coefficients, padded_q, tile_splits)
            # Sum the FP32 split numerators using the normalized online weights.
            merged = weighted_split_sum(partial, coefficients)
        result = merged.reshape(inner_heads, padded_q, width)
        if decode:
            out.copy_(result[:, :group].reshape_as(out))
        else:
            out[first:first + count].copy_(result[:, :count].transpose(0, 1))
    return out
