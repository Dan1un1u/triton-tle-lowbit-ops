"""Project the K pages written by the current prefill chunk into their Cube layout."""
import triton
import triton.language as tl

from resident_key import _store_k
from write_joint import _dense_start


@triton.jit
def _promote_recent_keys(
    raw_key, raw_scale, slots, codes, scales, words,
    CODE_PAGE: tl.constexpr, SCALE_PAGE: tl.constexpr, CAPACITY: tl.constexpr, TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    slot, dense = _dense_start(slots, tile, CAPACITY, TILE)
    row = tl.arange(0, TILE)
    col = tl.arange(0, 128)
    if dense:
        page = slot.to(tl.int64) // 128
        token = slot % 128 + row
        source = token * 2 + head
        raw = tl.load(raw_key + page * CODE_PAGE + source[:, None] * 128 + col[None, :])
        scale = tl.load(raw_scale + page * SCALE_PAGE + source)
        target = (page * 2 + head) * 128 + token
        _store_k(codes, scales, words, target, raw, scale)
    else:
        for offset in range(TILE):
            current = tl.load(slots + tile * TILE + offset)
            if (current >= 0) & (current < CAPACITY):
                page = current.to(tl.int64) // 128
                token = current % 128
                source = token * 2 + head
                raw = tl.load(raw_key + page * CODE_PAGE + source * 128 + col)
                scale = tl.load(raw_scale + page * SCALE_PAGE + source)
                target = (page * 2 + head) * 128 + token
                tl.store(codes + target * 128 + col, raw)
                tl.store(scales + target, scale)
                encoded = (scale * (1.0 / 64)).to(tl.int32, bitcast=True) & -8192
                tl.store(words + target * 2 + tl.arange(0, 2),
                         tl.where(tl.arange(0, 2) == 0, encoded, 0))


def promote_recent_keys(key, resident, slots):
    assert key.bits == 8 and key.codes.shape == resident.codes.shape
    assert key.codes.stride()[1:] == (256, 128, 1) and key.scales.stride()[1:] == (2, 1)
    assert slots.shape == (8192,) and slots.is_contiguous()
    _promote_recent_keys[(256, 2, 1)](
        key.codes, key.scales, slots, resident.packed_codes, resident.packed_scales, resident.words,
        key.codes.stride(0), key.scales.stride(0), key.codes.shape[0] * 128, 32,
        num_warps=4, multibuffer=False,
    )
