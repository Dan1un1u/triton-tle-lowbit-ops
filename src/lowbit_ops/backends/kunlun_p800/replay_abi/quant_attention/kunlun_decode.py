"""Decode Attention over the resident P800 pages in physical order."""

from contextlib import contextmanager
from contextvars import ContextVar
import os

import torch
import triton
import triton.language as tl

from portable.int8_dot import expanded_int8_dot, restore_kunlun_int8_units, use_kunlun_native_int8

from .decode_qk_reuse import reuse_query_qk
from .kunlun_merge import weighted_split_sum


@triton.jit
def _physical_qk(q, k, result, PAGES: tl.constexpr, PAGE: tl.constexpr, KV: tl.constexpr,
                 GROUP: tl.constexpr, WIDTH: tl.constexpr, CODE_PAGE: tl.constexpr,
                 NATIVE_INT8: tl.constexpr = False):
    head, page = tl.program_id(0), tl.program_id(1)
    row, token, dim = tl.arange(0, GROUP), tl.arange(0, PAGE), tl.arange(0, WIDTH)
    query_row = head * GROUP + row
    cache_row = token * KV + head
    query = tl.load(q + query_row[:, None] * WIDTH + dim[None, :])
    key = tl.load(k + page * CODE_PAGE + cache_row[:, None] * WIDTH + dim[None, :])
    if NATIVE_INT8:
        acc = tl.dot(query, tl.trans(key), out_dtype=tl.int32)
        scores = restore_kunlun_int8_units(acc)
    else:
        scores = expanded_int8_dot(query, tl.trans(key))
    start = (query_row * PAGES + page) * PAGE
    tl.store(result + start[:, None] + token[None, :], scores)


@triton.jit
def _physical_softmax_unmasked(
    scores, q_scales, key_steps, counts, probabilities, peaks, masses,
    PAGES: tl.constexpr, PAGE: tl.constexpr, GROUP: tl.constexpr,
    TILE: tl.constexpr, SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    pages = tl.program_id(1) * TILE + tl.arange(0, TILE)
    token = tl.arange(0, PAGE)
    stat = row * PAGES + pages
    offsets = stat[:, None] * PAGE + token[None, :]
    score = tl.load(scores + offsets)
    query_step = tl.load(q_scales + row) * SCALE
    key_offsets = ((row // GROUP) * PAGES + pages[:, None]) * PAGE + token[None, :]
    key_step = tl.load(key_steps + key_offsets)
    count = tl.load(counts + pages[:, None] * PAGE + token[None, :])
    valid = count > 0
    score = tl.where(valid, (score * query_step) * key_step, -65504.0)
    peak = tl.max(score, axis=1)
    shifted = tl.where(valid, score - peak[:, None], 0.0)
    weight = tl.where(valid, tl.exp(shifted), 0.0)
    row_mass = tl.sum(weight * count, axis=1)
    # Preserve FP16 rounding before multiplying by physical page multiplicity.
    probability = weight.to(tl.float16).to(tl.float32) * count
    tl.store(probabilities + offsets, probability.to(tl.float16))
    tl.store(peaks + stat, peak)
    tl.store(masses + stat, row_mass)


@triton.jit
def _physical_softmax_four_page_tail(
    scores, q_scales, key_steps, counts, probabilities, peaks, masses,
    PAGES: tl.constexpr, PAGE: tl.constexpr, GROUP: tl.constexpr, SCALE: tl.constexpr,
):
    # Four Q rows and four final physical pages form 16 statistics without padding.
    lane = tl.arange(0, 16)
    row = tl.program_id(0) * 4 + lane // 4
    page = PAGES - 4 + lane % 4
    token = tl.arange(0, PAGE)
    stat = row * PAGES + page
    offsets = stat[:, None] * PAGE + token[None, :]
    score = tl.load(scores + offsets)
    query_step = tl.load(q_scales + row) * SCALE
    key_offsets = ((row // GROUP) * PAGES + page)[:, None] * PAGE + token[None, :]
    key_step = tl.load(key_steps + key_offsets)
    count = tl.load(counts + page[:, None] * PAGE + token[None, :])
    valid = count > 0
    score = tl.where(valid, (score * query_step[:, None]) * key_step, -65504.0)
    peak = tl.max(score, axis=1)
    shifted = tl.where(valid, score - peak[:, None], 0.0)
    weight = tl.where(valid, tl.exp(shifted), 0.0)
    row_mass = tl.sum(weight * count, axis=1)
    probability = weight.to(tl.float16).to(tl.float32) * count
    tl.store(probabilities + offsets, probability.to(tl.float16))
    tl.store(peaks + stat, peak)
    tl.store(masses + stat, row_mass)


@triton.jit
def _physical_pv(p, v, scales, counts, partial,
                 PAGES: tl.constexpr, PAGE: tl.constexpr, KV: tl.constexpr, GROUP: tl.constexpr,
                 WIDTH: tl.constexpr, CODE_PAGE: tl.constexpr, SCALE_PAGE: tl.constexpr,
                 FOLD_SCALE: tl.constexpr):
    head, page = tl.program_id(0), tl.program_id(1)
    row, token, dim = tl.arange(0, GROUP), tl.arange(0, PAGE), tl.arange(0, WIDTH)
    score_row = (head * GROUP + row) * PAGES + page
    cache_row = token * KV + head
    prob = tl.load(p + score_row[:, None] * PAGE + token[None, :])
    codes = tl.load(v + page * CODE_PAGE + cache_row[:, None] * WIDTH + dim[None, :])
    step = tl.load(scales + page * SCALE_PAGE + cache_row)
    used = tl.load(counts + page * PAGE + token) > 0
    step = tl.where(used, step, 0.0)
    if FOLD_SCALE:
        prob = (prob.to(tl.float32) * step[None, :]).to(tl.float16)
        values = codes.to(tl.float16)
    else:
        values = (codes.to(tl.float32) * step[:, None]).to(tl.float16)
    product = tl.dot(prob, values, out_dtype=tl.float32)
    tl.store(partial + score_row[:, None] * WIDTH + dim[None, :], product)


@triton.jit
def _physical_pv_grouped(p, v, scales, counts, weights, partial,
                         pages: tl.constexpr, page_size: tl.constexpr, kv_heads: tl.constexpr,
                         group: tl.constexpr, width: tl.constexpr, code_page: tl.constexpr,
                         scale_page: tl.constexpr, parts: tl.constexpr, pages_per_part: tl.constexpr,
                         first_page: tl.constexpr, first_part: tl.constexpr,
                         operand_ready: tl.constexpr = False):
    head, part = tl.program_id(0), tl.program_id(1)
    query_rows = head * group + tl.arange(0, group)
    slots, dim = tl.arange(0, page_size), tl.arange(0, width)
    cache_rows = slots * kv_heads + head
    result = tl.zeros((group, width), tl.float32)
    for offset in range(pages_per_part):
        page = first_page + part * pages_per_part + offset
        positions = page * page_size + slots
        prob = tl.load(p + query_rows[:, None] * pages * page_size + positions[None, :])
        codes = tl.load(v + page * code_page + cache_rows[:, None] * width + dim[None, :])
        if not operand_ready:
            step = tl.load(scales + page * scale_page + cache_rows)
            step = tl.where(tl.load(counts + positions) > 0, step, 0.0)
            prob = (prob.to(tl.float32) * step[None, :]).to(tl.float16)
        tile = tl.dot(prob, codes.to(tl.float16), out_dtype=tl.float32)
        weight = tl.load(weights + query_rows * pages + page)
        result += tile * weight[:, None]
    split_rows = query_rows * parts + first_part + part
    tl.store(partial + split_rows[:, None] * width + dim[None, :], result)


_page_counts_scope = ContextVar("p800_decode_page_counts", default=None)
_NATIVE_PAGE_COUNT_CALLS = 0
_NATIVE_PAGE_COUNT_CAPTURE_CALLS = 0
_PV_SINGLE_CAPTURE_CALLS = 0
_ACTIVE_CAPTURE_CALLS = 0
_ACTIVE_PLANS_CAPTURED = 0
_PV_MERGE_CAPTURE_CALLS = 0


@contextmanager
def share_decode_page_counts():
    """Reuse page counts within one model forward, including graph capture."""
    token = _page_counts_scope.set({})
    try:
        yield
    finally:
        _page_counts_scope.reset(token)


def _build_page_counts(page_ids, lengths, pages, page):
    if (os.environ.get("FLAGOS_P800_NATIVE_DECODE_PAGE_COUNTS") == "1"
            and (pages,page) == (260,128)
            and page_ids.dtype == lengths.dtype == torch.int32
            and 0 < page_ids.numel() <= 260 and page_ids.is_contiguous()
            and lengths.numel() == 1):
        from backends.kunlun_p800.native_decode_counts import native_page_counts

        global _NATIVE_PAGE_COUNT_CALLS, _NATIVE_PAGE_COUNT_CAPTURE_CALLS
        result = native_page_counts(page_ids,lengths,pages,page)
        _NATIVE_PAGE_COUNT_CALLS += 1
        if torch.cuda.is_current_stream_capturing():
            _NATIVE_PAGE_COUNT_CAPTURE_CALLS += 1
        return result
    device = page_ids.device
    safe_ids = page_ids.clamp(0, pages - 1).long()
    offsets = torch.arange(page_ids.numel(), device=device, dtype=torch.int32) * page
    filled = (lengths[0] - offsets).clamp(0, page)
    valid = (page_ids >= 0) & (page_ids < pages)
    full = ((filled == page) & valid).int()
    tail = torch.where((filled < page) & valid, filled, 0)
    full_pages = torch.zeros(pages, device=device, dtype=torch.int32).scatter_add_(0, safe_ids, full)
    partial_page = torch.zeros_like(full_pages).scatter_add_(0, safe_ids, tail)
    tokens = torch.arange(page, device=device, dtype=torch.int32)
    # A page can occur more than once in the logical sequence.
    return (full_pages[:, None] + (tokens[None, :] < partial_page[:, None]).int()).float()


def _decode_page_counts(page_ids, lengths, pages, page):
    shared = _page_counts_scope.get()
    if shared is None:
        return _build_page_counts(page_ids, lengths, pages, page)
    key = (page_ids.data_ptr(), page_ids.shape, page_ids.stride(), page_ids.dtype,
           lengths.data_ptr(), lengths.dtype, pages, page)
    counts = shared.get(key)
    if counts is None:
        counts = _build_page_counts(page_ids, lengths, pages, page)
        shared[key] = counts
    return counts


def _shared_groups(counts, index):
    """The page plan follows the existing *one forward pass* counts cache.

    Only the address is shared. The captured active_groups program still
    reads the current device counts every step. Do not reuse across requests.
    """
    global _ACTIVE_PLANS_CAPTURED
    from .decode_active import encode_groups,plan
    shared=_page_counts_scope.get()
    if shared is None or counts.shape!=(260,128) or not counts.is_contiguous():
        raise RuntimeError("Active Decode needs one shared physical page-count buffer")
    key=("active",counts.data_ptr())
    if key not in shared:
        flags=torch.empty(99,device=counts.device,dtype=torch.int32)
        encode_groups[(5,)](counts,flags,enable_fp_fusion=False)
        shared[key]=flags
        if torch.cuda.is_current_stream_capturing():
            _ACTIVE_PLANS_CAPTURED+=1
    return shared[key],plan(index)


def physical_decode(q, k, v, page_ids, lengths, scale, out):
    """Apply the logical page table to the scores instead of gathering K/V."""
    pages, page, kv_heads, width = k.codes.shape
    group = q.codes.size(1) // kv_heads
    device = q.codes.device
    counts = _decode_page_counts(page_ids, lengths, pages, page)

    rows = kv_heads * group
    native_qk = (
        (page, kv_heads, group, width) == (128, 4, 8, 128)
        and os.environ.get("FLAGOS_P800_NATIVE_DECODE_QK") == "1"
        and use_kunlun_native_int8()
    )
    batch4 = native_qk and pages == 260 and os.environ.get("FLAGOS_P800_DECODE_QK_BATCH4") == "1"
    fold_value_scale = os.environ.get("FLAGOS_P800_FOLD_DECODE_V") == "1"
    grouped_pv = fold_value_scale and (pages, page, kv_heads, group, width) == (260, 128, 4, 8, 128)
    raw_operand = (grouped_pv and q.scales.is_contiguous()
        and os.environ.get("FLAGOS_P800_DECODE_VECTOR_OPERAND") == "1")
    resident = (k.page_scale_head_major and v.page_scale_head_major
        and k.scales.stride() == v.scales.stride())
    bridge = False
    bridge_variant = "current"
    page_major = False
    if (raw_operand and batch4 and resident and k.scales.stride()[1:] == (1,128)
            and os.environ.get("FLAGOS_P800_DECODE_PAIR_VECTOR") == "1"
            and os.environ.get("FLAGOS_P800_DECODE_FP16_SCORE_BRIDGE") == "1"):
        from backends.kunlun_p800.raw_prefill import raw_prefill_available
        bridge = raw_prefill_available()
        if bridge:
            from backends.kunlun_p800.raw_decode import _FP16_BRIDGE_PAGE_VARIANTS

            bridge_variant = os.environ.get("FLAGOS_P800_DECODE_FP16_BRIDGE_VARIANT", "current")
            page_major = bridge_variant in _FP16_BRIDGE_PAGE_VARIANTS
    shape = (pages,kv_heads,group,page) if page_major else (kv_heads,group,pages,page)
    score = torch.empty(shape, dtype=torch.float16 if bridge else torch.float32,device=device)
    qk_options = dict(enable_fp_fusion=False,num_stages=1) if native_qk else {}
    live=None
    if page_major:
        try:
            import pv_features
        except ModuleNotFoundError as exc:
            if exc.name!="pv_features":
                raise
            pv_features=None
        mode=getattr(pv_features,"DECODE_LIVE",0)
        if mode:
            if (not batch4 or bridge_variant!="group8_stats_shared" or
                    os.environ.get("FLAGOS_P800_DECODE_PV_HANDOFF")!="combined"):
                raise RuntimeError("Active Decode is only supported with the verified grouped path")
            live=_shared_groups(counts,mode)
    if batch4:
        reuse_query_qk(q.codes, k.codes, score, page_major=page_major,live=live)
    else:
        _physical_qk[(kv_heads, pages)](
            q.codes, k.codes, score, pages, page, kv_heads, group, width,
            k.codes.stride(0), native_qk, **qk_options,
        )
    ready = None
    if raw_operand:
        from backends.kunlun_p800.raw_decode import try_prepare_decode_pv

        ready = try_prepare_decode_pv(score,q.scales,k.scales,v.scales,counts,scale,
                                      resident_scales=resident,bridge_variant=bridge_variant,
                                      live_tile=live[1][3] if live else 0)
        if live and ready is None:
            raise RuntimeError("Inactive groups have no scores; the counted bridge must consume them")

    fast_softmax = (pages, page, rows, group) == (260, 128, 32, 8) and (
        os.environ.get("FLAGOS_P800_FAST_DECODE_SOFTMAX") == "1"
    )
    if ready is None:
        if page_major:
            raise RuntimeError("Page-major QK scores require the grouped FP16 bridge")
        key_steps = k.scales.permute(2, 0, 1).contiguous()
        if fast_softmax:
            p16 = torch.empty_like(score, dtype=torch.float16)
            peak = torch.empty((rows, pages), dtype=torch.float32, device=device)
            mass = torch.empty_like(peak)
            args = (score, q.scales, key_steps, counts, p16, peak, mass, pages, page, group)
            _physical_softmax_unmasked[(rows, 4)](*args, 64, scale, exp_range=":0")
            _physical_softmax_four_page_tail[(rows // 4,)](*args, scale, exp_range=":0")
        else:
            score *= q.scales.reshape(kv_heads, group, 1, 1) * scale
            score = (score * key_steps[:, None]).masked_fill(counts[None, None] == 0, -65504.0)
            peak = score.amax(dim=-1, keepdim=True)
            p = (score - peak).exp()
            mass = (p * counts).sum(dim=-1).reshape(rows, pages)
            p16 = (p.half().float() * counts).half().contiguous()
        peak = peak.reshape(rows, pages)
        weights = (peak - peak.amax(dim=1, keepdim=True)).exp()
        weights /= (weights * mass).sum(dim=1, keepdim=True).clamp_min(1.0)
    else:
        p16, weights = ready

    value_scales = v.scales
    if ready is None and v.page_scale_head_major:
        value_scales = value_scales.contiguous()
    if grouped_pv:
        # Retain each page's FP16 probability rounding and combine eight PV
        # contributions on chip before writing an FP32 split numerator.
        parts = 33
        product = torch.empty((rows, parts, width), dtype=torch.float32, device=device)
        args = (p16, v.codes, value_scales, counts, weights, product, pages, page, kv_heads,
                group, width, v.codes.stride(0), value_scales.stride(0), parts)
        options = dict(operand_ready=ready is not None, enable_fp_fusion=False, num_stages=1)
        variant = (os.environ.get("FLAGOS_P800_DECODE_PV_HANDOFF", "current")
                   if bridge and ready is not None else "current")
        unified = variant in ("single_launch", "combined")
        local_merge = (variant in ("native_merge", "combined")
                       and out.dtype == torch.bfloat16 and out.is_contiguous())
        if unified or local_merge:
            from .decode_pv_handoff import merge_local, pv_one_launch
        if live:
            global _ACTIVE_CAPTURE_CALLS
            if not unified or not local_merge:
                raise RuntimeError("Counted bridge requires the original local PV reduction")
            from .decode_active import pv_live
            pv_live[(132,)](p16,v.codes,weights,product,live[0],v.codes.stride(0),live[1][2],True,
                           enable_fp_fusion=False,num_stages=1)
            if torch.cuda.is_current_stream_capturing():
                _ACTIVE_CAPTURE_CALLS+=1
        elif unified:
            pv_one_launch[(kv_heads, parts)](p16, v.codes, weights, product, v.codes.stride(0),
                                            enable_fp_fusion=False, num_stages=1)
        else:
            _physical_pv_grouped[(kv_heads, 32)](*args, 8, 0, 0, **options)
            _physical_pv_grouped[(kv_heads, 1)](*args, 4, 256, 32, **options)
        if local_merge and os.environ.get("FLAGOS_P800_DECODE_MERGE_O_QUANT") == "1":
            from backends.kunlun_p800.decode_attention_o_quant import publish_decode_o_activation

            publish_decode_o_activation(product, out)
        elif local_merge:
            merge_local[(rows // 4,)](product, out.view(torch.int32), enable_fp_fusion=False)
        else:
            weighted_split_sum(product, None, out.view(rows, width))
        if (unified or local_merge) and torch.cuda.is_current_stream_capturing():
            global _PV_SINGLE_CAPTURE_CALLS, _PV_MERGE_CAPTURE_CALLS
            _PV_SINGLE_CAPTURE_CALLS += int(unified)
            _PV_MERGE_CAPTURE_CALLS += int(local_merge)
    else:
        product = torch.empty((rows, pages, width), dtype=torch.float32, device=device)
        _physical_pv[(kv_heads, pages)](p16, v.codes, value_scales, counts, product, pages, page, kv_heads,
                                        group, width, v.codes.stride(0), value_scales.stride(0), fold_value_scale)
        weighted_split_sum(product, weights, out.view(rows, width))
    return out
