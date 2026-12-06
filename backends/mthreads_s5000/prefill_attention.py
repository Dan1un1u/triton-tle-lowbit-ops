"""Gather logical KV pages once for the S5000 8K Prefill attention tiles."""

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _gather_paged_kv_prefill(
    k, v, ks, vs, table, lengths, packed_k, packed_v, packed_scale,
    pages: tl.constexpr, kv_heads: tl.constexpr, width: tl.constexpr, page_size: tl.constexpr,
    table_width: tl.constexpr, k_page_stride: tl.constexpr, v_page_stride: tl.constexpr,
    k_scale_stride: tl.constexpr, v_scale_stride: tl.constexpr, capacity: tl.constexpr,
):
    logical_page = tl.program_id(0)
    head = tl.program_id(1)
    page = tl.load(table + logical_page, logical_page < table_width, -1)
    slot = tl.arange(0, page_size)
    token = logical_page * page_size + slot
    dim = tl.arange(0, width)
    valid = (page >= 0) & (page < pages) & (token < tl.load(lengths))
    page = tl.maximum(page, 0).to(tl.int64)
    scale_row = slot * kv_heads + head
    key_index = (page * k_page_stride + scale_row * width)[:, None] + dim[None, :]
    value_index = (page * v_page_stride + head * width * page_size
                   + dim[None, :] * page_size + slot[:, None])
    key = tl.load(k + key_index, valid[:, None], 0)
    value = tl.load(v + value_index, valid[:, None], 0).to(tl.float32)
    key_scale = tl.load(ks + page * k_scale_stride + scale_row, valid, -1.0)
    value_scale = tl.load(vs + page * v_scale_stride + scale_row, valid, 0.0)

    # K is token-major and V is feature-major within each logical KV head.
    row = head * capacity + token
    offset = row[:, None] * width + dim[None, :]
    value_offset = (head * width + dim[None, :]) * capacity + token[:, None]
    tl.store(packed_k + offset, key)
    tl.store(packed_v + value_offset, value * value_scale[:, None])
    tl.store(packed_scale + row, key_scale)


@triton.jit
def _attention_prefill_packed(
    q_desc, qs, k_desc, v_desc, ks, lengths, offsets, out,
    queries: tl.constexpr, context: tl.constexpr, capacity: tl.constexpr,
    heads: tl.constexpr, kv_heads: tl.constexpr, width: tl.constexpr,
    block_q: tl.constexpr, block_k: tl.constexpr, scale: tl.constexpr,
):
    q0 = tl.program_id(0) * block_q
    head = tl.program_id(1)
    kv_head = head // (heads // kv_heads)
    seq = tl.minimum(tl.maximum(tl.load(lengths), 0), context)
    first = tl.load(offsets)
    last = tl.load(offsets + 1)
    q_count = last - first
    valid_layout = (first >= 0) & (last <= queries) & (q_count > 0) & (q_count <= seq)
    query = q0 + tl.arange(0, block_q)
    valid = valid_layout & (query < q_count)
    q_rows = (first + query) * heads + head
    q_pos = seq - q_count + query
    query_tile = q_desc.load([tl.where(valid_layout & (q0 < q_count), first + q0, 0), head * width])
    query_scale = tl.load(qs + q_rows, valid, 0.0)
    causal_end = tl.minimum(seq, seq - q_count + q0 + block_q)
    end = tl.where(valid_layout & (q0 < q_count), causal_end, 0)

    maximum = tl.full((block_q,), -float("inf"), tl.float32)
    denominator = tl.zeros((block_q,), tl.float32)
    numerator = tl.zeros((width, block_q), tl.float32)
    for start in range(0, end, block_k):
        row = kv_head * capacity + start
        key = k_desc.load([row, 0])
        key_scale = tl.load(ks + row + tl.arange(0, block_k))
        scores = tl.dot(key, tl.trans(query_tile), out_dtype=tl.int32).to(tl.float32)
        scores *= key_scale[:, None] * query_scale[None, :] * scale
        mask = (key_scale[:, None] >= 0) & valid[None, :]
        if start + block_k > seq - q_count + q0 + 1:
            key_pos = start + tl.arange(0, block_k)
            mask &= key_pos[:, None] <= q_pos[None, :]
        scores = tl.where(mask, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=0))
        anchor = tl.where(next_max == -float("inf"), 0.0, next_max)
        rescale = tl.exp2(maximum - anchor)
        weights = tl.exp2(scores - anchor[None, :])
        denominator = denominator * rescale + tl.sum(weights, axis=0)
        value = v_desc.load([kv_head * width, start])
        numerator = tl.dot(value, weights.to(tl.float16), numerator * rescale[None, :])
        maximum = next_max

    result = tl.trans(numerator / tl.maximum(denominator, 1.0)[None, :])
    dim = tl.arange(0, width)
    tl.store(out + q_rows[:, None] * width + dim[None, :], result, valid[:, None])


def prefill_paged_attention(q, k, v, block_table, seq_lens, offsets, out, context, scale):
    """Run the packed path when paged KV and the 8K single-request tile fit."""
    queries, heads, width = q.codes.shape
    pages, page_size, kv_heads, _ = k.codes.shape
    if (q.codes.device.type != "musa" or q.bits != 8 or not k.page_strided or not v.page_transposed
            or (queries, heads, width, page_size, kv_heads) != (8192, 32, 128, 64, 4)
            or v.codes.shape != k.codes.shape or out.shape != q.codes.shape
            or out.dtype != torch.bfloat16 or not out.is_contiguous()
            or block_table.ndim != 2 or block_table.size(0) != 1 or not block_table.is_contiguous()
            or seq_lens.numel() != 1 or offsets.numel() != 2 or not queries <= context <= 32768):
        return False

    block_q = 32
    capacity = triton.cdiv(context, page_size) * page_size
    key_shape = (kv_heads * capacity, width)
    value_shape = (kv_heads * width, capacity)
    key = torch.empty(key_shape, dtype=torch.int8, device=q.codes.device)
    value = torch.empty(value_shape, dtype=torch.float16, device=q.codes.device)
    key_scale = torch.empty((kv_heads * capacity,), dtype=torch.float32, device=q.codes.device)
    _gather_paged_kv_prefill[(capacity // page_size, kv_heads)](
        k.codes, v.codes, k.scales, v.scales, block_table, seq_lens, key, value, key_scale,
        pages, kv_heads, width, page_size, block_table.size(1), k.codes.stride(0), v.codes.stride(0),
        k.scales.stride(0), v.scales.stride(0), capacity, num_warps=4,
    )

    row_width = heads * width
    query_descriptor = TensorDescriptor(q.codes, [queries, row_width], [row_width, 1], [block_q, width])
    key_descriptor = TensorDescriptor(key, key_shape, [width, 1], [page_size, width])
    value_descriptor = TensorDescriptor(value, value_shape, [capacity, 1], [width, page_size])
    _attention_prefill_packed[(queries // block_q, heads)](
        query_descriptor, q.scales, key_descriptor, value_descriptor, key_scale, seq_lens, offsets, out,
        queries, context, capacity, heads, kv_heads, width, block_q, page_size, scale * math.log2(math.e),
        num_warps=4, num_stages=1,
    )
    return True
