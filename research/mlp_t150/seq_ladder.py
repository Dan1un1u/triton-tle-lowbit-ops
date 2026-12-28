"""Unequal multi-stage pipeline with consecutive wire addresses in every stage.

Within a 32-code group the original order and the E2M7 packet are preserved.
The transmitted row index is stripe *prefix* + token * groups + local group.
The consumer restores the final token order in its normal decode pass.
"""

import torch
import triton
import triton.language as tl
import seq_interleave as si
import seq_contiguous as cc
from tp_float import _unshift


@triton.jit
def _pull(B, Y, WIDTHS: tl.constexpr, GR: tl.constexpr):
    row = tl.program_id(0) * GR + tl.arange(0, GR)
    out = row * 0
    for step in tl.static_range(len(WIDTHS)):
        start = 0
        for prev in tl.static_range(step):
            start += WIDTHS[prev]
        cur = row - start * 128
        width = WIDTHS[step] // 32
        val = (cur // width) * 64 + start // 32 + cur % width
        out = tl.where(cur >= 0, val, out)
    lane = tl.arange(0, 32)
    p = B.to(tl.pointer_type(tl.uint8))
    lo = tl.load(p + row[:, None] * 32 + lane[None, :]).to(tl.int32)
    bits = tl.load(p + 8388608 + row[:, None] * 8 + tl.arange(0, 8)[None, :]).to(
        tl.int32
    )
    hi = tl.reshape(tl.join(bits & 15, bits >> 4), (GR, 16))
    exp = tl.reshape(tl.join(hi & 3, hi >> 2), (GR, 32))
    d = tl.load(p + 10485760 + row).to(tl.int32)
    tl.store(Y + out[:, None] * 32 + lane[None, :], _unshift(lo, exp, d))


def run(pair, args, w, spec, info=None, retain=False):
    widths, blocks, last, gr = spec
    assert sum(widths) == 2048 and len(widths) == len(blocks) + 1
    assert all(c % 256 == 0 and c > 0 for c in widths)
    assert gr in (16, 32, 64, 128)
    assert all(x in (32, 64, 128, 256) for x in blocks)
    assert last in (8, 16, 32, 64)
    assert w.dtype == torch.float32 and w.is_contiguous() and w.numel() == 32768
    assert pair.words >= 8388608 and args[-1].numel() == 383
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=args[0].device, dtype=torch.bfloat16)
    t = torch.empty((32768, 2048), device=out.device, dtype=out.dtype)
    mat = (*args[:6], t, *args[6:])
    local = out.chunk(2)[pair.rank]
    remote = out.chunk(2)[1 - pair.rank]
    send = w, peer, local
    opt = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    kernels = [si._piece[(384 * (widths[0] // 256),)](*mat, 0, widths[0], 4, **opt)]
    begin = 0
    for n, g in enumerate(blocks):
        prev, post = widths[n : n + 2]
        nt = 128 * (prev // g + 3 * (post // 256))
        kernels.append(
            cc._strip_tx[(nt,)](*mat, *send, begin, prev, post, g, 2, 0, 4, **opt)
        )
        begin += prev
    drain = widths[-1]
    kernels.append(
        cc._strip_tail[(128 * drain // last,)](
            t, *send, drain, last, 2, num_warps=4, enable_fp_fusion=False
        )
    )
    pair.fence()
    kernels.append(_pull[(262144 // gr,)](own, remote, widths, gr, num_warps=4))
    if info is not None:
        for j, h in enumerate(kernels):
            info[str(j)] = dict(
                registers=h.n_regs, spill=h.n_spills, shared=h.metadata.shared
            )
    return (out, t) if retain else out
