"""Group K-head and V programs in one launch while giving each its own UB lifetime."""
import triton
import triton.language as tl

from resident_key import _key_row, _key_tile
from write_joint import _dense_start, _dense_write, _single_row


@triton.jit
def write_split_resident_kv(
    k, v, slots, v_head_scale, kc, ks, words, vc, vs,
    K_TS: tl.constexpr, K_HS: tl.constexpr, V_TS: tl.constexpr, V_HS: tl.constexpr,
    V_CS: tl.constexpr, V_SS: tl.constexpr, CAP: tl.constexpr, K_TOKENS: tl.constexpr,
):
    task = tl.program_id(0)
    group, role = task // 4, task % 4
    if role < 2:
        key_slot, dense = _dense_start(slots, group, CAP, K_TOKENS)
        first = group * K_TOKENS
        if dense:
            _key_tile(k, kc, ks, words, first, key_slot, role, K_TS, K_HS, K_TOKENS)
        else:
            for token in range(first, first + K_TOKENS):
                slot = tl.load(slots + token)
                if (slot >= 0) & (slot < CAP):
                    _key_row(k, kc, ks, words, token, slot, role, K_TS, K_HS)
    else:
        val_tile = 2 * group + role - 2
        val_slot, dense = _dense_start(slots, val_tile, CAP, K_TOKENS // 2)
        first_row = val_tile * K_TOKENS
        if dense:
            _dense_write(v, vc, vs, v_head_scale, first_row, val_slot, V_TS, V_HS,
                         V_CS, V_SS, K_TOKENS, True, True, False)
        else:
            for row in range(first_row, first_row + K_TOKENS):
                slot = tl.load(slots + row // 2)
                _single_row(v, vc, vs, v_head_scale, row, slot, V_TS, V_HS, V_CS, V_SS, CAP, True)


def write(k, v, slots, key, value, v_head_scales, *, key_tokens):
    assert key_tokens in (32, 64) and k.shape == v.shape == (8192, 2, 128)
    assert slots.shape == (8192,)
    write_split_resident_kv[(8192 // key_tokens * 4, 1, 1)](
        k, v, slots, v_head_scales, key.packed_codes, key.packed_scales, key.words,
        value.codes, value.scales, *k.stride()[:2], *v.stride()[:2],
        value.codes.stride(0), value.scales.stride(0), value.codes.shape[0] * 128, key_tokens,
        num_warps=4, multibuffer=False, enable_fp_fusion=False,
    )
