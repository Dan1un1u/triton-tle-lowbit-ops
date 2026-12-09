"""Write the batch-one Qwen3 K and V rows to the reserved INT8 cache together."""

import triton
import triton.language as tl

from lowbit_ops.ops.attention.cache import _quantize_token_row, _validate_cache_write


@triton.jit
def _write_kv_pair(
    Key, Value, Slot, KCode, KScale, VCode, VScale,
    K_HEAD_STRIDE: tl.constexpr, V_HEAD_STRIDE: tl.constexpr,
    K_CODE_PAGE: tl.constexpr, K_SCALE_PAGE: tl.constexpr,
    V_CODE_PAGE: tl.constexpr, V_SCALE_PAGE: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    head = tl.program_id(0)
    slot = tl.load(Slot)
    if tl.program_id(1) == 0:
        _quantize_token_row(
            Key, KCode, KScale, 0, head, slot, 4, 128, 0, K_HEAD_STRIDE, 128,
            CAPACITY, False, True, 128, 64, K_CODE_PAGE, K_SCALE_PAGE, False,
        )
    else:
        _quantize_token_row(
            Value, VCode, VScale, 0, head, slot, 4, 128, 0, V_HEAD_STRIDE, 128,
            CAPACITY, False, True, 128, 64, V_CODE_PAGE, V_SCALE_PAGE, False,
        )


def write_decode_kv(key, value, slot, key_cache, value_cache, *, num_warps=2):
    """Encode K/V in one launch while preserving the runtime's existing update point."""
    pages, page_size, heads = _validate_cache_write(key, value, slot, key_cache, value_cache)
    if key.shape[0] != 1 or (page_size, heads) != (64, 4):
        raise ValueError("BW1000 Decode KV writing expects one token and four KV heads")
    if any(cache.bits != 8 or cache.width != 128 or cache.page_transposed or cache.page_head_major
           for cache in (key_cache, value_cache)):
        raise ValueError("BW1000 Decode KV writing expects slot-major INT8 pages of width 128")
    _write_kv_pair[(heads, 2)](
        key, value, slot, key_cache.codes, key_cache.scales, value_cache.codes, value_cache.scales,
        key.stride(1), value.stride(1), key_cache.codes.stride(0), key_cache.scales.stride(0),
        value_cache.codes.stride(0), value_cache.scales.stride(0), pages * page_size, num_warps=num_warps,
    )
