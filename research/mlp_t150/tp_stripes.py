"""Extra stripe counts and data-placement controls on the regular TP partition."""

import torch
import triton
import triton.language as tl
import tp_concurrent as tp
from tp_float import _unshift


@triton.jit
def _read_done(B, Y, row, dst, R: tl.constexpr):
    col = tl.arange(0, 32)
    loc = dst[:, None] * 32 + col[None, :]
    p = B.to(tl.pointer_type(tl.uint8))
    val = tl.load(Y + loc).to(tl.float32)
    lo = tl.load(p + row[:, None] * 32 + col[None, :]).to(tl.int32)
    bits = tl.load(p + 16777216 + row[:, None] * 8 + tl.arange(0, 8)[None, :]).to(
        tl.int32
    )
    hi = tl.reshape(tl.join(bits & 15, bits >> 4), (R, 16))
    exp = tl.reshape(tl.join(hi & 3, hi >> 2), (R, 32))
    d = tl.load(p + 20971520 + row).to(tl.int32)
    tl.store(Y + loc, val + _unshift(lo, exp, d))


@triton.jit
def _tp_table(B, Y, OFFSETS: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    # Input is stripe-major. Blocks of R groups never cross a stripe.
    slot = tl.program_id(0) // (65536 // R)
    dst = tl.zeros((R,), tl.int32)
    for j in tl.static_range(1, len(OFFSETS)):
        base = OFFSETS[j - 1]
        hi = OFFSETS[j]
        rel = row - base * 65536
        # Positive endpoints are multiples of 256 channels.
        width = (hi - base) * 8
        new = (rel // width) * 64 + base * 8 + rel % width
        dst = tl.where((slot >= base) & (slot < hi), new, dst)
    _read_done(B, Y, row, dst, R)


def run(pair, args, w, config, retain=False, info=None):
    text, g, drain, r = config
    sizes = tuple(int(i) * 256 for i in text)
    assert sum(sizes) == 2048 and min(sizes) >= 256
    assert g in (128, 256, 512) and drain in (16, 32, 64) and r in (8, 16, 32, 64)
    assert w.numel() == 65536 and w.is_contiguous() and w.dtype == torch.float32
    assert pair.words * 2 >= 21495808 and args[-1].numel() == 383
    own, remote = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=w.device, dtype=torch.bfloat16)
    t = torch.empty((65536, 2048), device=w.device, dtype=out.dtype)
    mat = (*args[:5], t, *args[5:])
    opt = dict(num_warps=16, num_stages=2, enable_fp_fusion=False)
    start = 0
    offsets = [0]
    ops = [tp._tp_first[(383 * (sizes[0] // 256),)](*mat, sizes[0], **opt)]
    for width, nxt in zip(sizes, sizes[1:]):
        grid = 128 * (2 * width // g + 3 * (nxt // 256))
        ops.append(
            tp._tp_step[(grid,)](*mat, w, remote, out, start, width, nxt, g, **opt)
        )
        start += width
        offsets.append(start // 256)
    offsets.append(8)
    last = sizes[-1]
    ops.append(
        tp._tp_end[(256 * last // drain,)](
            t, w, remote, out, last, drain, num_warps=4, enable_fp_fusion=False
        )
    )
    pair.fence()
    ops.append(_tp_table[(524288 // r,)](own, out, tuple(offsets), r, num_warps=4))
    if info is not None:
        info.update(
            {
                j: dict(reg=k.n_regs, spill=k.n_spills, shared=k.metadata.shared)
                for j, k in enumerate(ops)
            }
        )
    return (out, t) if retain else out
