"""Prepare FP16 PV operands and normalize split statistics on the XPU3 vector cores."""

from functools import cache
import os

import torch
import triton
import triton.language as tl

from .raw_prefill import raw_prefill_available

_PAIR_VECTOR_CALLS = 0
_PAIR_VECTOR_CAPTURE_CALLS = 0
_FP16_BRIDGE_CAPTURE_CALLS = 0
_SHARED_PAGE_STATS_CAPTURE_CALLS = 0
_LIVE_BRIDGE_CAPTURE_CALLS = 0
_FP16_BRIDGE_VARIANT_CAPTURE_CALLS = {}
_FP16_BRIDGE_SCHEDULES = {"current": (2, 96), "group8_page": (8, 24),
                          "group8_stats_packet": (8, 24), "group8_stats_packet_32": (8, 32),
                          "group8_stats_direct": (8, 32), "group8_stats_shared": (8, 64)}
_FP16_BRIDGE_PACKET_VARIANTS = ("group8_stats_packet", "group8_stats_packet_32",
                                "group8_stats_direct", "group8_stats_shared")
_FP16_BRIDGE_PAGE_VARIANTS = ("group8_page", *_FP16_BRIDGE_PACKET_VARIANTS)



@cache
def _decode_kernels():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def page_pv_operand_paired(scores, qs, ks, vs, counts, ready, peaks, masses,
                        TILE: tl.constexpr, SCALE: tl.constexpr):
        tle.raw.call(raw_prefill_payloads.prepare_pages_grouped_2, (
            scores, qs, ks, vs, counts, ready, peaks, masses, tl.program_id(0),
            tl.full((), TILE, tl.int32), tl.full((), SCALE, tl.float32),
        ))

    @triton.jit
    def page_weights(peaks, masses, weights):
        tle.raw.call(raw_prefill_payloads.normalize_page_stats, (peaks, masses, weights, tl.program_id(0)))

    return page_pv_operand_paired, page_weights


@cache
def _resident_decode_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def page_pv_operand_resident(scores, qs, ks, vs, counts, ready, peaks, masses,
                                  TILE: tl.constexpr, SCALE: tl.constexpr, PAGE_STRIDE: tl.constexpr):
        tle.raw.call(raw_prefill_payloads.prepare_pages_grouped_resident_2, (
            scores, qs, ks, vs, counts, ready, peaks, masses, tl.program_id(0),
            tl.full((), TILE, tl.int32), tl.full((), SCALE, tl.float32),
            tl.full((), PAGE_STRIDE, tl.int32),
        ))

    return page_pv_operand_resident


@cache
def _pair_vector_kernel():
    from triton.experimental import tle
    from . import decode_pair_vector_payload as payload

    @triton.jit
    def paired_vector(scores,qs,ks,vs,counts,ready,peaks,masses,
                      TILE:tl.constexpr,SCALE:tl.constexpr,STRIDE:tl.constexpr):
        tle.raw.call(payload.decode_pair_vector_raw,(
            scores,qs,ks,vs,counts,ready,peaks,masses,tl.program_id(0),
            tl.full((),TILE,tl.int32),tl.full((),SCALE,tl.float32),
            tl.full((),STRIDE,tl.int32),
        ))

    return paired_vector


@cache
def _pair_vector_bridge_kernel():
    from triton.experimental import tle
    from . import decode_fp16_bridge_payload as payload

    @triton.jit
    def bridge(scores,qs,ks,vs,counts,ready,peaks,masses,TILE:tl.constexpr,SCALE:tl.constexpr,
               STRIDE:tl.constexpr,VARIANT:tl.constexpr):
        arguments = (
            scores,qs,ks,vs,counts,ready,peaks,masses,tl.program_id(0),
            tl.full((),TILE,tl.int32),tl.full((),SCALE,tl.float32),
            tl.full((),STRIDE,tl.int32),
        )
        if VARIANT == "group8_stats_packet":
            tle.raw.call(payload.decode_pair_fp16_bridge_group8_stats, arguments)
        elif VARIANT == "group8_page":
            tle.raw.call(payload.decode_pair_fp16_bridge_group8_page,arguments)
        else:
            tle.raw.call(payload.decode_pair_fp16_bridge_raw,arguments)

    return bridge


@cache
def _normalize_packed_stats_kernel():
    from triton.experimental import tle
    from . import raw_prefill_payloads

    @triton.jit
    def page_weights_direct(stats, weights):
        tle.raw.call(raw_prefill_payloads.normalize_packed_page_stats, (stats, weights, tl.program_id(0)))

    return page_weights_direct


@cache
def _normalize_shared_page_weights_kernel():
    from triton.experimental import tle
    from . import decode_norm_shared_payload as payload

    @triton.jit
    def page_weights_shared(stats, weights):
        tle.raw.call(payload.normalize_sm8, (stats, weights, tl.program_id(0)))

    return page_weights_shared


@cache
def _live_bridge_kernel():
    from triton.experimental import tle
    from . import decode_live_payload as payload

    @triton.jit
    def live_bridge(scores,qs,ks,vs,counts,ready,peaks,masses,TILE:tl.constexpr,
                    SCALE:tl.constexpr,STRIDE:tl.constexpr,MAPPED:tl.constexpr):
        args=(scores,qs,ks,vs,counts,ready,peaks,masses,tl.program_id(0),
              tl.full((),TILE,tl.int32),tl.full((),SCALE,tl.float32),
              tl.full((),STRIDE,tl.int32))
        if MAPPED:
            tle.raw.call(payload.bridge_live_mapped,args)
        else:
            tle.raw.call(payload.bridge_live_first,args)
    return live_bridge


def try_prepare_decode_pv(scores, query_scales, key_scales, value_scales, counts, scale, *,
                          resident_scales=False, bridge_variant="current", live_tile=0):
    """Return P with V scales applied, plus normalized page weights for the split PV."""
    if not raw_prefill_available():
        return None

    device = scores.device
    if resident_scales:
        if (key_scales.stride() != value_scales.stride()
                or key_scales.stride()[1:] != (1, 128)):
            raise ValueError("resident scales must use matching page, head, token storage")
        key_steps, value_steps = key_scales, value_scales
    else:
        key_steps = key_scales.permute(2, 0, 1).contiguous()
        value_steps = value_scales.permute(2, 0, 1).contiguous()
    ready = (torch.empty((4, 8, 260, 128), device=device, dtype=torch.float16)
             if bridge_variant in _FP16_BRIDGE_PAGE_VARIANTS else torch.empty_like(scores, dtype=torch.float16))
    weights = torch.empty((32, 260), device=device, dtype=torch.float32)
    prepare, normalize = _decode_kernels()
    optimized = resident_scales and os.environ.get("FLAGOS_P800_DECODE_PAIR_VECTOR") == "1"
    bridge = optimized and scores.dtype == torch.float16
    variant = bridge_variant if bridge else "current"
    packed_stats = variant in _FP16_BRIDGE_PACKET_VARIANTS
    if packed_stats:
        peaks = torch.empty((4, 260, 8, 2), device=device, dtype=torch.float32)
        masses = peaks
    else:
        peaks = torch.empty_like(weights)
        masses = torch.empty_like(weights)
    heads, tile = _FP16_BRIDGE_SCHEDULES[variant] if bridge else (2, 96 if optimized else 64)
    if live_tile:
        if variant!="group8_stats_shared" or not optimized or not resident_scales:
            raise RuntimeError("Refusing unguarded reads of skipped score pages")
        tile=abs(live_tile)
    grid = (triton.cdiv(weights.numel() // heads, tile),)
    args = (scores, query_scales, key_steps, value_steps, counts, ready, peaks, masses, tile, scale)
    if optimized:
        global _PAIR_VECTOR_CALLS, _PAIR_VECTOR_CAPTURE_CALLS, _FP16_BRIDGE_CAPTURE_CALLS
        if live_tile:
            global _LIVE_BRIDGE_CAPTURE_CALLS
            _live_bridge_kernel()[grid](*args, key_steps.stride(0), live_tile>0, enable_fp_fusion=False)
            if torch.cuda.is_current_stream_capturing():
                _LIVE_BRIDGE_CAPTURE_CALLS+=1
        elif bridge:
            kernel_variant = "group8_stats_packet" if packed_stats else variant
            _pair_vector_bridge_kernel()[grid](*args, key_steps.stride(0), kernel_variant, enable_fp_fusion=False)
        else:
            _pair_vector_kernel()[grid](*args, key_steps.stride(0), enable_fp_fusion=False)
        _PAIR_VECTOR_CALLS += 1
        if torch.cuda.is_current_stream_capturing():
            _PAIR_VECTOR_CAPTURE_CALLS += 1
            if bridge:
                _FP16_BRIDGE_CAPTURE_CALLS += 1
                _FP16_BRIDGE_VARIANT_CAPTURE_CALLS[variant] = _FP16_BRIDGE_VARIANT_CAPTURE_CALLS.get(variant, 0) + 1
    elif resident_scales:
        _resident_decode_kernel()[grid](*args, key_steps.stride(0), enable_fp_fusion=False)
    else:
        prepare[grid](*args, enable_fp_fusion=False)
    if variant == "group8_stats_shared":
        global _SHARED_PAGE_STATS_CAPTURE_CALLS
        _normalize_shared_page_weights_kernel()[(4,)](peaks, weights, enable_fp_fusion=False)
        if torch.cuda.is_current_stream_capturing():
            _SHARED_PAGE_STATS_CAPTURE_CALLS += 1
    elif variant == "group8_stats_direct":
        _normalize_packed_stats_kernel()[(8,)](peaks, weights, enable_fp_fusion=False)
    else:
        if packed_stats:
            # Bridge writes all eight heads' statistics with one DMA per page.
            stats_by_head = peaks.permute(3, 0, 2, 1).contiguous().view(2, 32, 260)
            peaks, masses = stats_by_head[0], stats_by_head[1]
        normalize[(8,)](peaks, masses, weights, enable_fp_fusion=False)
    return ready, weights
