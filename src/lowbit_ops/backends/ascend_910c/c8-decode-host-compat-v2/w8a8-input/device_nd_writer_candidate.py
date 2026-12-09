"""Write dense BNSD INT8 KV one contiguous row per head."""

import triton
import triton.language as tl

from c8_graph_kv import quantize


@triton.jit
def _write_head_rows(key, value, key_scale, value_scale, dest_k, dest_v, position, live,
                     H: tl.constexpr, D: tl.constexpr, CAP: tl.constexpr,
                     PREDICATED: tl.constexpr):
    lane = tl.arange(0, D)
    for head in tl.static_range(H):
        column = head * D + lane
        target = tl.multiple_of((head * CAP + position) * D, D) + lane
        k = quantize(tl.load(key + column), tl.load(key_scale + column))
        v = quantize(tl.load(value + column), tl.load(value_scale + column))
        if PREDICATED:
            tl.store(dest_k + target, k, live)
            tl.store(dest_v + target, v, live)
        else:
            tl.store(dest_k + target, k)
            tl.store(dest_v + target, v)


@triton.jit
def write_dense_nd_head_rows(key, value, key_scale, value_scale, dest_k, dest_v, slot, mask,
                             PAGE: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                             PREFIX: tl.constexpr, CAP: tl.constexpr,
                             MAKE_MASK: tl.constexpr, BRANCH: tl.constexpr):
    mapped = tl.load(slot).to(tl.int32)
    tail = mapped % PAGE
    live = mapped >= 0
    if BRANCH:
        if live:
            _write_head_rows(key, value, key_scale, value_scale, dest_k, dest_v, PREFIX + tail,
                             live, H, D, CAP, False)
    else:
        _write_head_rows(key, value, key_scale, value_scale, dest_k, dest_v, PREFIX + tail,
                         live, H, D, CAP, True)

    if MAKE_MASK:
        future = tl.arange(0, PAGE)
        tl.store(mask + PREFIX + future, (future > tail) | ~live)
