"""Update the separate reserved K/V pages in a shared grid."""
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from quant_attention.cache import _quantize_token_row, _round_and_clamp


@triton.jit
def _dense_start(slots, tile, CAPACITY: tl.constexpr, TOKENS: tl.constexpr):
    first_token = tile * TOKENS
    first_slot = tl.load(slots + first_token)
    lane = tl.arange(0, TOKENS)
    span = tl.load(slots + first_token + lane)
    consecutive = tl.min((span == first_slot + lane).to(tl.int32), axis=0) != 0
    in_page = (first_slot % 128 + TOKENS <= 128)
    use_dense = consecutive & in_page & (first_slot >= 0) & (first_slot <= CAPACITY - TOKENS)
    return first_slot, use_dense


@triton.jit
def _dense_write(source, codes, scales, head_scales, first_row, first_slot,
                 TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
                 CODE_STRIDE: tl.constexpr, SCALE_STRIDE: tl.constexpr,
                 ROWS: tl.constexpr, FIXED: tl.constexpr, MAGIC_ROUND: tl.constexpr,
                 INPUT_MAX: tl.constexpr):
    row = first_row + tl.arange(0, ROWS)
    head = row % 2
    offset = (row // 2) * TOKEN_STRIDE + head * HEAD_STRIDE
    col = tl.arange(0, 128)
    raw = tle.load(source + offset[:, None] + col[None, :], is_async=False)
    x = raw.to(tl.float32)
    if FIXED:
        scale = tl.load(head_scales + head)
    else:
        if INPUT_MAX:
            maximum = tl.max(tl.abs(raw), axis=1).to(tl.float32)
        else:
            maximum = tl.max(tl.abs(x), axis=1)
        scale = tl.where(maximum > 0.0, tl.div_rn(maximum, 127.0), 1.0)
    if MAGIC_ROUND:
        bounded = tl.maximum(tl.minimum(tl.div_rn(x, scale[:, None]), 127.0), -127.0)
        encoded = ((bounded + 12582912.0) - 12582912.0).to(tl.int8)
    else:
        encoded = _round_and_clamp(x, scale[:, None], 127.0)
    page = first_slot.to(tl.int64) // 128
    in_page = (first_slot % 128) * 2
    tl.store(codes + page * CODE_STRIDE + in_page * 128 + tl.arange(0, ROWS * 128),
             encoded.reshape((ROWS * 128,)))
    tl.store(scales + page * SCALE_STRIDE + in_page + tl.arange(0, ROWS), scale)


@triton.jit
def _single_row(source, codes, scales, head_scales, row, slot,
                TS: tl.constexpr, HS: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
                CAPACITY: tl.constexpr, FIXED: tl.constexpr):
    _quantize_token_row(source, codes, scales, row // 2, row % 2, slot, 2, 128,
                        TS, HS, 128, CAPACITY, False, True, 128, 128, CS, SS, True,
                        head_scales if FIXED else None)


@triton.jit
def _write_one(source, codes, scales, head_scales, slots, tile,
               TS: tl.constexpr, HS: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
               CAPACITY: tl.constexpr, ROWS: tl.constexpr, FIXED: tl.constexpr):
    first_slot, dense = _dense_start(slots, tile, CAPACITY, ROWS // 2)
    first_row = tile * ROWS
    if dense:
        _dense_write(source, codes, scales, head_scales, first_row, first_slot,
                     TS, HS, CS, SS, ROWS, FIXED, False, False)
    else:
        for row in range(first_row, first_row + ROWS):
            slot = tl.load(slots + row // 2)
            _single_row(source, codes, scales, head_scales, row, slot,
                        TS, HS, CS, SS, CAPACITY, FIXED)


@triton.jit
def write_kv_pages_joint(
    k, v, kc, ks, vc, vs, slots, value_scales,
    K_TS: tl.constexpr, K_HS: tl.constexpr, V_TS: tl.constexpr, V_HS: tl.constexpr,
    K_CS: tl.constexpr, K_SS: tl.constexpr, V_CS: tl.constexpr, V_SS: tl.constexpr,
    CAPACITY: tl.constexpr, ROWS: tl.constexpr, INTERLEAVE: tl.constexpr,
    MAGIC_ROUND: tl.constexpr, INPUT_MAX: tl.constexpr,
):
    task = tl.program_id(0)
    if INTERLEAVE:
        tile = task // 2
        if (task & 1) == 0:
            _write_one(k, kc, ks, value_scales, slots, tile, K_TS, K_HS, K_CS, K_SS, CAPACITY, ROWS, False)
        else:
            _write_one(v, vc, vs, value_scales, slots, tile, V_TS, V_HS, V_CS, V_SS, CAPACITY, ROWS, True)
    else:
        first_slot, dense = _dense_start(slots, task, CAPACITY, ROWS // 2)
        first_row = task * ROWS
        if dense:
            _dense_write(k, kc, ks, value_scales, first_row, first_slot,
                         K_TS, K_HS, K_CS, K_SS, ROWS, False, MAGIC_ROUND, INPUT_MAX)
            _dense_write(v, vc, vs, value_scales, first_row, first_slot,
                         V_TS, V_HS, V_CS, V_SS, ROWS, True, MAGIC_ROUND, False)
        else:
            for row in range(first_row, first_row + ROWS):
                slot = tl.load(slots + row // 2)
                _single_row(k, kc, ks, value_scales, row, slot, K_TS, K_HS, K_CS, K_SS, CAPACITY, False)
                _single_row(v, vc, vs, value_scales, row, slot, V_TS, V_HS, V_CS, V_SS, CAPACITY, True)


def write_joint(k, v, slots, key_cache, value_cache, value_scales, *,
                rows, interleave=False, magic_round=False, input_max=False):
    assert k.shape == v.shape == (8192, 2, 128)
    assert slots.shape == (8192,) and k.stride(-1) == v.stride(-1) == 1
    assert key_cache.bits == value_cache.bits == 8 and key_cache.codes.shape == value_cache.codes.shape
    pages, page_len = key_cache.codes.shape[:2]
    assert page_len == 128 and k.shape[0] * 2 % rows == 0
    grid = (k.shape[0] * 2 // rows * (2 if interleave else 1), 1, 1)
    write_kv_pages_joint[grid](
        k, v, key_cache.codes, key_cache.scales, value_cache.codes, value_cache.scales,
        slots, value_scales, *k.stride()[:2], *v.stride()[:2],
        key_cache.codes.stride(0), key_cache.scales.stride(0),
        value_cache.codes.stride(0), value_cache.scales.stride(0), pages * page_len,
        rows, interleave, magic_round, input_max, num_warps=4, multibuffer=False, enable_fp_fusion=False,
    )
