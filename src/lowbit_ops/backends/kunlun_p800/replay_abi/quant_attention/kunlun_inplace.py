"""P800 Prefill with one FP32 state and transposed QK and PV tiles."""

import os

import torch
import triton
import triton.language as tl

from .kunlun_causal import fixed_anchor_mass_is_safe, fixed_anchor_rows_are_safe


QUERY_TILE = 128
KEY_TILE = 256
QUERY_GROUP = 4 * QUERY_TILE
MASS_COLUMNS = 16
SHIFT = 6.0
MAX_REPAIR_ROWS = 64


@triton.jit
def _query(q, tokens: tl.constexpr, row, bq: tl.constexpr):
    block = tl.make_block_ptr(q, (tokens, 128), (128, 1), (row, 0), (bq, 128), (1, 0))
    return tl.load(block)


@triton.jit
def _value(v, tile, bk: tl.constexpr):
    block = tl.make_block_ptr(v + tile * 144 * bk, (144, bk), (bk, 1), (0, 0), (144, bk), (1, 0))
    return tl.load(block)


@triton.jit
def _accumulator(out, tokens: tl.constexpr, row, bq: tl.constexpr):
    return tl.make_block_ptr(out, (144, tokens), (tokens, 1), (0, row), (144, bq), (1, 0))


@triton.jit
def _pv(score, value, previous, shift: tl.constexpr):
    probability = tl.exp(score - shift).to(tl.bfloat16)
    return tl.dot(value, probability, previous, out_dtype=tl.float32)


@triton.jit
def _masked_pv(score, value, mask, previous, shift: tl.constexpr):
    probability = (tl.exp(score - shift) * mask).to(tl.bfloat16)
    return tl.dot(value, probability, previous, out_dtype=tl.float32)


@triton.jit
def _visible(q, k, v, out, tokens: tl.constexpr, keys: tl.constexpr,
             span: tl.constexpr, bq: tl.constexpr, bk: tl.constexpr, shift: tl.constexpr,
             add_to_out: tl.constexpr = False, key_stride: tl.constexpr = 0, value_stride: tl.constexpr = 0,
             causal_prefix: tl.constexpr = -1):
    head = tl.program_id(1)
    group = tl.program_id(0)
    if causal_prefix >= 0:
        # Pair short and long visible lengths. Adjacent heads reverse the pair order.
        groups: tl.constexpr = tokens // (4 * bq)
        rank = group // 2
        group = tl.where((group + head) % 2 == 0, rank, groups - 1 - rank)
    start = group * 4 * bq
    if causal_prefix >= 0:
        left = 0
        row = start
        steps = (causal_prefix + row) // bk
    elif span:
        # A span of queries sees the entire preceding span of keys.
        left = start // span * (2 * span)
        row = left + span + start % span
        steps: tl.constexpr = span // bk
    else:
        left = 0
        row = start
        steps: tl.constexpr = keys // bk

    query = q + head * tokens * 128
    a = tl.trans(_query(query, tokens, row, bq))
    b = tl.trans(_query(query, tokens, row + bq, bq))
    c = tl.trans(_query(query, tokens, row + 2 * bq, bq))
    d = tl.trans(_query(query, tokens, row + 3 * bq, bq))
    kv_head = head // 8
    key_offset = kv_head * (key_stride if key_stride else keys * 128)
    key = tl.make_block_ptr(k + key_offset, (keys, 128), (128, 1),
                            (left, 0), (bk, 128), (1, 0))
    values = v + kv_head * (value_stride if value_stride else keys * 144)
    result = out + head * tokens * 144
    out_a = _accumulator(result, tokens, row, bq)
    out_b = _accumulator(result, tokens, row + bq, bq)
    out_c = _accumulator(result, tokens, row + 2 * bq, bq)
    out_d = _accumulator(result, tokens, row + 3 * bq, bq)
    if span or add_to_out:
        ra = tl.load(out_a)
        rb = tl.load(out_b)
        rc = tl.load(out_c)
        rd = tl.load(out_d)
    else:
        ra = tl.zeros((144, bq), tl.float32)
        rb, rc, rd = ra, ra, ra

    for tile in range(steps):
        kt = tl.load(key)
        vt = _value(values, left // bk + tile, bk)
        sa = tl.dot(kt, a, out_dtype=tl.float32)
        sb = tl.dot(kt, b, out_dtype=tl.float32)
        sc = tl.dot(kt, c, out_dtype=tl.float32)
        sd = tl.dot(kt, d, out_dtype=tl.float32)
        ra = _pv(sa, vt, ra, shift)
        rb = _pv(sb, vt, rb, shift)
        rc = _pv(sc, vt, rc, shift)
        rd = _pv(sd, vt, rd, shift)
        key = tl.advance(key, (bk, 0))

    tl.store(out_a, ra)
    tl.store(out_b, rb)
    tl.store(out_c, rc)
    tl.store(out_d, rd)


@triton.jit
def _diagonal(q, k, v, mask, out, tokens: tl.constexpr, keys: tl.constexpr,
              bq: tl.constexpr, bk: tl.constexpr, shift: tl.constexpr, half: tl.constexpr,
              key_stride: tl.constexpr = 0, value_stride: tl.constexpr = 0):
    head = tl.program_id(1)
    group = tl.program_id(0) * 2 * bk
    row = group + half * bk
    query = q + head * tokens * 128
    a = tl.trans(_query(query, tokens, row, bq))
    b = tl.trans(_query(query, tokens, row + bq, bq))
    kv_head = head // 8
    key_offset = kv_head * (key_stride if key_stride else keys * 128)
    key = tl.make_block_ptr(k + key_offset, (keys, 128), (128, 1),
                            (group, 0), (bk, 128), (1, 0))
    values = v + kv_head * (value_stride if value_stride else keys * 144)
    ra = tl.zeros((144, bq), tl.float32)
    rb = tl.zeros((144, bq), tl.float32)
    if half:
        full_key = tl.load(key)
        full_value = _value(values, group // bk, bk)
        ra = _pv(tl.dot(full_key, a, out_dtype=tl.float32), full_value, ra, shift)
        rb = _pv(tl.dot(full_key, b, out_dtype=tl.float32), full_value, rb, shift)

    diagonal_key = tl.load(tl.advance(key, (half * bk, 0)))
    diagonal_value = _value(values, group // bk + half, bk)
    mask_a = tl.make_block_ptr(mask, (bk, bk), (bk, 1), (0, 0), (bk, bq), (1, 0))
    mask_b = tl.advance(mask_a, (0, bq))
    ra = _masked_pv(tl.dot(diagonal_key, a, out_dtype=tl.float32), diagonal_value, tl.load(mask_a), ra, shift)
    rb = _masked_pv(tl.dot(diagonal_key, b, out_dtype=tl.float32), diagonal_value, tl.load(mask_b), rb, shift)

    result = out + head * tokens * 144
    tl.store(_accumulator(result, tokens, row, bq), ra)
    tl.store(_accumulator(result, tokens, row + bq, bq), rb)


def _value_panels(value):
    heads, tokens, width = value.shape
    panels = torch.empty((heads, tokens // KEY_TILE, width + MASS_COLUMNS, KEY_TILE),
                         dtype=value.dtype, device=value.device)
    panels[:, :, :width].copy_(value.view(heads, -1, KEY_TILE, width).transpose(-1, -2))
    panels[:, :, width:].fill_(1)
    return panels


def _packed_page_view(rows):
    """Expose the adjacent INT8 codes and FP32 steps of a reserved KV page."""
    codes, scales = rows.codes, rows.scales
    if (not rows.page_strided or rows.page_head_major or rows.page_transposed
            or codes.dtype != torch.int8 or scales.dtype != torch.float32):
        return None
    pages, slots, heads, width = codes.shape
    code_bytes = slots * heads * width
    page_bytes = codes.stride(0)
    used_bytes = code_bytes + slots * heads * 4
    if (codes.stride()[1:] != (heads * width, width, 1)
            or scales.stride()[1:] != (heads, 1) or scales.stride(0) * 4 != page_bytes
            or used_bytes > page_bytes or code_bytes % 4
            or codes.untyped_storage().data_ptr() != scales.untyped_storage().data_ptr()
            or scales.data_ptr() != codes.data_ptr() + code_bytes):
        return None
    return codes.as_strided((pages, used_bytes), (page_bytes, 1))


def _fold_pages(rows, page_ids, dtype, packed=None):
    heads = rows.codes.size(2)
    width = rows.width
    if packed is not None:
        _, slots, _, _ = rows.codes.shape
        code_bytes = slots * heads * width
        selected = packed.index_select(0, page_ids)
        codes = selected[:, :code_bytes].view(-1, slots, heads, width)
        scales = selected[:, code_bytes:].view(torch.float32).view(-1, slots, heads)
        restored = (codes.float() * scales[..., None]).to(dtype)
        return restored.view(-1, heads, width).transpose(0, 1).contiguous()

    codes = rows.codes.index_select(0, page_ids).reshape(-1, heads, width).transpose(0, 1)
    scales = rows.scales.index_select(0, page_ids).reshape(-1, heads).transpose(0, 1)
    return (codes.float() * scales[..., None]).to(dtype).contiguous()


def _record_bad_anchor_rows(mass, values, span, failures):
    if fixed_anchor_mass_is_safe(mass, values, span):
        return True
    if failures is None or not bool(values.abs().amax() < 1e18):
        return False
    rows = torch.nonzero(~fixed_anchor_rows_are_safe(mass, span).cpu())
    if rows.size(0) == 0 or rows.size(0) > MAX_REPAIR_ROWS:
        return False
    failures.append(rows)
    return True


def _prefill(query, past_key, past_value, key, value, out, *, tail_panels=None, prefix_panels=None, joined=None):
    heads, tokens, width = query.shape
    options = dict(exp_range="-72:48", isCloseMemoryAsync=True, num_stages=1)
    failures = [] if os.environ.get("FLAGOS_P800_PREFILL_ROW_REPAIR") == "1" else None
    output_shape = (heads, width + MASS_COLUMNS, tokens)
    tail = torch.empty(output_shape, dtype=torch.float32, device=query.device)
    if tail_panels is None:
        tail_panels = _value_panels(value)
    positions = torch.arange(KEY_TILE, dtype=torch.int32, device=query.device)
    mask = (positions[:, None] <= positions[None, :]).float()
    for half in (0, 1):
        _diagonal[(tokens // QUERY_GROUP, heads)](
            query, key, tail_panels, mask, tail, tokens, tokens, QUERY_TILE, KEY_TILE, SHIFT, half,
            key_stride=key.stride(0), value_stride=tail_panels.stride(0), **options,
        )
    current = tail.transpose(1, 2)
    mass = current[..., width]
    balanced = (
        (heads, tokens, width) == (32, 8192, 128)
        and (past_key is None or joined is not None and past_key.size(1) in (8192, 16384, 24576))
        and os.environ.get("FLAGOS_P800_PREFILL_BALANCED_VISIBLE") == "1"
    )
    if balanced:
        whole_key, whole_value, whole_panels = joined if joined is not None else (key, value, tail_panels)
        total = whole_key.size(1)
        _visible[(tokens // QUERY_GROUP, heads)](
            query, whole_key, whole_panels, tail, tokens, total, 0, QUERY_TILE, KEY_TILE, SHIFT,
            add_to_out=True, key_stride=whole_key.stride(0), value_stride=whole_panels.stride(0),
            causal_prefix=total - tokens, **options,
        )
        # All weights are nonnegative and use the same anchor, so the final
        # mass also bounds every weight produced by the merged loop.
        if not _record_bad_anchor_rows(mass, whole_value, total, failures):
            return False
    else:
        # Each iteration updates the same partial output. The intervals are disjoint.
        for level in range((tokens // QUERY_GROUP).bit_length() - 1):
            span = QUERY_GROUP << level
            _visible[(tokens // (2 * QUERY_GROUP), heads)](
                query, key, tail_panels, tail, tokens, tokens, span, QUERY_TILE, KEY_TILE, SHIFT,
                key_stride=key.stride(0), value_stride=tail_panels.stride(0), **options,
            )
        if not _record_bad_anchor_rows(mass, value, tokens, failures):
            return False
        if past_key is not None:
            prefix = past_key.size(1)
            if prefix_panels is None:
                prefix_panels = _value_panels(past_value)
            _visible[(tokens // QUERY_GROUP, heads)](
                query, past_key, prefix_panels, tail, tokens, prefix, 0, QUERY_TILE, KEY_TILE, SHIFT,
                add_to_out=True, key_stride=past_key.stride(0), value_stride=prefix_panels.stride(0), **options,
            )
            if not _record_bad_anchor_rows(mass, past_value, tokens + prefix, failures):
                return False
    if failures:
        from .kunlun_repair import repair_prefill_rows

        rejected = torch.cat(failures).unique(dim=0)
        if rejected.size(0) > MAX_REPAIR_ROWS:
            return False
        indices, fixed = repair_prefill_rows(query, key, value, past_key, past_value, rejected)
        if not bool(fixed.isfinite().all()):
            return False
    out.copy_((current[..., :width] / mass[..., None].clamp_min(1e-20)).transpose(0, 1))
    if failures:
        out.view(-1, width).index_copy_(0, indices, fixed.to(out.dtype))
    return True


def inplace_paged_prefill(q, k, v, page_ids, out, scale, *, query_fp16=None):
    """Prefill with one accumulator per causal output tile and a checked anchor."""
    tokens = q.codes.size(0)
    page_size = k.codes.size(1)
    prefix_pages = page_ids.numel() - tokens // page_size
    current_ids = page_ids[prefix_pages:]
    if query_fp16 is None:
        query_fp16 = (q.codes.float() * (q.scales[..., None] * scale)).transpose(0, 1).half().contiguous()
    prefix = prefix_pages * page_size
    if prefix_pages > 0 and prefix % KEY_TILE == 0 and tokens % KEY_TILE == 0:
        packed_key, packed_value = _packed_page_view(k), _packed_page_view(v)
        if packed_key is not None and packed_value is not None:
            key = _fold_pages(k, page_ids, torch.float16, packed_key)
            value = _fold_pages(v, page_ids, torch.bfloat16, packed_value)
            panels = _value_panels(value)
            split = prefix // KEY_TILE
            return _prefill(query_fp16, key[:, :prefix], value[:, :prefix], key[:, prefix:], value[:, prefix:], out,
                            tail_panels=panels[:, split:], prefix_panels=panels[:, :split], joined=(key, value, panels))

    key = _fold_pages(k, current_ids, torch.float16)
    value = _fold_pages(v, current_ids, torch.bfloat16)
    past_key = past_value = None
    if prefix_pages:
        past_ids = page_ids[:prefix_pages]
        past_key = _fold_pages(k, past_ids, torch.float16)
        past_value = _fold_pages(v, past_ids, torch.bfloat16)
    return _prefill(query_fp16, past_key, past_value, key, value, out)
