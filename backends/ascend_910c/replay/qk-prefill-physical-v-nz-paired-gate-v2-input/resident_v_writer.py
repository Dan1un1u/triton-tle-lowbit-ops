"""Quantize each V row once, then write both cache views with the K/V update."""
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from quant_attention.cache import _round_and_clamp
from resident_key import _key_row, _key_tile
from write_joint import _dense_start


@triton.jit
def _store_v_tile(v, vc, vs, nz, scales, token, slot,
                  TS: tl.constexpr, HS: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
                  TOKENS: tl.constexpr):
    rows = tl.arange(0, 2 * TOKENS)
    cols = tl.arange(0, 128)
    head = rows % 2
    source = (token + rows // 2).to(tl.int64) * TS + head * HS
    raw = tle.load(v + source[:, None] + cols[None, :], is_async=False).to(tl.float32)
    scale = tl.load(scales + head)
    bounded = tl.maximum(tl.minimum(tl.div_rn(raw, scale[:, None]), 127.0), -127.0)
    codes = ((bounded + 12582912.0) - 12582912.0).to(tl.int8)

    page = slot.to(tl.int64) // 128
    first_row = slot % 128
    canonical = tl.arange(0, 2 * TOKENS * 128)
    tl.store(vc + page * CS + first_row * 256 + canonical, codes.reshape((2 * TOKENS * 128,)))
    tl.store(vs + page * SS + first_row * 2 + rows, scale)

    packed = tl.permute(tl.reshape(codes.to(tl.bfloat16), (TOKENS, 2, 8, 16)), (1, 2, 0, 3))
    base = (page * 2 + tl.arange(0, 2)[:, None, None, None]) * 16384
    groups = tl.arange(0, 8)[None, :, None, None] * 2048
    slots = (first_row + tl.arange(0, TOKENS)[None, None, :, None]) * 16
    within = tl.arange(0, 16)[None, None, None, :]
    tl.store(nz + base + groups + slots + within, packed)


@triton.jit
def _store_v_row(v, vc, vs, nz, scales, token, slot, head,
                 TS: tl.constexpr, HS: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr):
    cols = tl.arange(0, 128)
    raw = tle.load(v + token.to(tl.int64) * TS + head * HS + cols, is_async=False).to(tl.float32)
    scale = tl.load(scales + head)
    codes = _round_and_clamp(raw, scale, 127.0)
    page = slot.to(tl.int64) // 128
    first_row = slot % 128
    canonical_row = first_row * 2 + head
    tl.store(vc + page * CS + canonical_row * 128 + cols, codes)
    tl.store(vs + page * SS + canonical_row, scale)
    packed = (page * 2 + head) * 16384 + (cols // 16) * 2048 + first_row * 16 + cols % 16
    tl.store(nz + packed, codes.to(tl.bfloat16))


@triton.jit
def write_resident_value_kv(
    k, v, slots, value_scales, kc, ks, words, vc, vs, nz,
    K_TS: tl.constexpr, K_HS: tl.constexpr, V_TS: tl.constexpr, V_HS: tl.constexpr,
    V_CS: tl.constexpr, V_SS: tl.constexpr, CAPACITY: tl.constexpr,
    K_TOKENS: tl.constexpr, V_TOKENS: tl.constexpr, KEY_TASKS: tl.constexpr,
):
    task = tl.program_id(0)
    if task < KEY_TASKS:
        tile = task // 2
        head = task % 2
        first = tile * K_TOKENS
        first_slot, dense = _dense_start(slots, tile, CAPACITY, K_TOKENS)
        if dense:
            _key_tile(k, kc, ks, words, first, first_slot, head, K_TS, K_HS, K_TOKENS)
        else:
            for token in range(first, first + K_TOKENS):
                slot = tl.load(slots + token)
                if (slot >= 0) & (slot < CAPACITY):
                    _key_row(k, kc, ks, words, token, slot, head, K_TS, K_HS)
    else:
        tile = task - KEY_TASKS
        first = tile * V_TOKENS
        first_slot, dense = _dense_start(slots, tile, CAPACITY, V_TOKENS)
        if dense:
            _store_v_tile(v, vc, vs, nz, value_scales, first, first_slot, V_TS, V_HS, V_CS, V_SS, V_TOKENS)
        else:
            for token in range(first, first + V_TOKENS):
                slot = tl.load(slots + token)
                if (slot >= 0) & (slot < CAPACITY):
                    for head in tl.static_range(2):
                        _store_v_row(v, vc, vs, nz, value_scales, token, slot, head,
                                     V_TS, V_HS, V_CS, V_SS)


def write(k, v, slots, key, val, scales, nz):
    pages, page_size = val.codes.shape[:2]
    assert k.shape == v.shape == (8192, 2, 128) and slots.shape == (8192,)
    assert page_size == 128
    key_tokens, value_tokens = 32, 8
    key_programs = k.shape[0] // key_tokens * 2
    value_programs = v.shape[0] // value_tokens
    write_resident_value_kv[(key_programs + value_programs, 1, 1)](
        k, v, slots, scales, key.packed_codes, key.packed_scales, key.words,
        val.codes, val.scales, nz, *k.stride()[:2], *v.stride()[:2],
        val.codes.stride(0), val.scales.stride(0), pages * page_size,
        key_tokens, value_tokens, key_programs,
        num_warps=4, multibuffer=False, enable_fp_fusion=False,
    )
