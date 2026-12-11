"""Native BF16 QKV quantization and the current reserved-page write contract."""

import torch
import triton
import triton.language as tl
from triton.experimental import tle

from . import decode_qkv_payload


CAPTURE_CALLS = 0


@triton.jit
def pack_decode_native(query, key, value, slot, qc, qs, kc, ks, vc, vs,
                       TILE: tl.constexpr, Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr,
                       V_STRIDE: tl.constexpr, CAPACITY: tl.constexpr,
                       KC_PAGE: tl.constexpr, KS_PAGE: tl.constexpr,
                       VC_PAGE: tl.constexpr, VS_PAGE: tl.constexpr,
                       K_HEAD_MAJOR: tl.constexpr, V_HEAD_MAJOR: tl.constexpr):
    tle.raw.call(decode_qkv_payload.quantize_decode_qkv_native, (
        query, key, value, slot, qc, qs, kc, ks, vc, vs, tl.program_id(0),
        tl.full((), TILE, tl.int32),
        tl.full((), Q_STRIDE, tl.int32), tl.full((), K_STRIDE, tl.int32),
        tl.full((), V_STRIDE, tl.int32), tl.full((), CAPACITY, tl.int32),
        tl.full((), KC_PAGE, tl.int32), tl.full((), KS_PAGE, tl.int32),
        tl.full((), VC_PAGE, tl.int32), tl.full((), VS_PAGE, tl.int32),
        tl.full((), K_HEAD_MAJOR, tl.int32), tl.full((), V_HEAD_MAJOR, tl.int32),
    ))


def write_native_decode_qkv(query, key, value, slots, q_result, k_cache, v_cache,
                            capacity, *, rows_per_task=4):
    pack_decode_native[(triton.cdiv(40, rows_per_task),)](
        query, key, value, slots, q_result.codes, q_result.scales,
        k_cache.codes, k_cache.scales, v_cache.codes, v_cache.scales,
        rows_per_task, query.stride(1), key.stride(1), value.stride(1), capacity,
        k_cache.codes.stride(0), k_cache.scales.stride(0),
        v_cache.codes.stride(0), v_cache.scales.stride(0),
        int(k_cache.page_scale_head_major), int(v_cache.page_scale_head_major),
        enable_fp_fusion=False,
    )
    if torch.cuda.is_current_stream_capturing():
        global CAPTURE_CALLS
        CAPTURE_CALLS += 1

