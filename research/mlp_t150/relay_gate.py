"""Token owner consumes two activation halves, without mirroring Gate weights.

Both ranks own all 8192 compressed model inputs but only 4096 routing rows.
After exchanging the inverse order and the tile descriptors, a producer
computes the 4096 tokens needed by the other side first. Interleave their
activation quantization and peer writes with local work. No CTA reads data
from another CTA of the same launch. Scale domains and all rounding are
unchanged. The next Down consumes the received row directly from the slot.
"""

import torch
import triton
import triton.language as tl
import mlp_kernels as mk
import order
import seq_shard
import fanout
from peer_combine import Buffer

# Two INT8 [32768,384] halves, two FP32[32768] scales, then input plan.
PITCH = 32768 * 384
META = 25 * 1024 * 1024


def view(base, ofs, dtype):
    result = Buffer(base.data_ptr() + ofs, base.device)
    result.dtype = dtype
    return result


@triton.jit
def _post_plan(Inv, Ends, Tiles, Table, Peer):
    i = tl.program_id(0)
    j = tl.arange(0, 256)
    if i < 128:
        k = i * 256 + j
        tl.store(Peer + k, tl.load(Inv + k))
    elif i == 128:
        p = tl.arange(0, 128)
        tl.store(Peer + 32768 + p, tl.load(Ends + p))
        tl.store(Peer + 32896 + p, tl.load(Tiles + p))
    else:
        tl.store(Peer + 33024 + j, tl.load(Table + j, j < 255, 128))


@triton.jit
def _calc_gate(X, W, S, D, Ends, Tiles, E, Y, job):
    tile = job // 3
    e = tl.load(E + tile, tile < 255, 128)
    if e < 128:
        left = tl.load(Ends + e - 1, e > 0, 0)
        top = tl.load(Ends + e)
        prev = tl.load(Tiles + e - 1, e > 0, 0)
        lo = left + (tile - prev) * 256
        col = job % 3
        if top - lo <= 128:
            seq_shard._gate(X, W, S, D, Y, e, lo, top, col, 0, 128)
        else:
            seq_shard._gate(X, W, S, D, Y, e, lo, top, col, 0, 256)


@triton.jit
def _send_values(G, Y, S, job, R: tl.constexpr):
    row = job * R + tl.arange(0, R)
    k = tl.arange(0, 64)
    i = row[:, None] * 192 + k[None, :]
    p = G.to(tl.pointer_type(tl.uint32)) + i
    a, b = mk._two_bf16(p)
    c, d = mk._two_bf16(p + 64)
    e, f = mk._two_bf16(p + 128)
    v = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(c), tl.abs(d)))
    s = tl.max(tl.maximum(v, tl.maximum(tl.abs(e), tl.abs(f))), 1) * (1.0 / 127.0)
    dst = Y.to(tl.pointer_type(tl.uint16)) + i
    mk._swiglu_store_pair(dst, a, b, s[:, None])
    mk._swiglu_store_pair(dst + 64, c, d, s[:, None])
    mk._swiglu_store_pair(dst + 128, e, f, s[:, None])
    tl.store(S + row, s)


@triton.jit
def _half_gate(X, W, S, D, Ends, Tiles, E, Y):
    _calc_gate(X, W, S, D, Ends, Tiles, E, Y, tl.program_id(0))


@triton.jit
def _gate_and_relay(
    X, W, S, D, Ends, Tiles, E, Y, Completed, Q, T, R: tl.constexpr, LEAD: tl.constexpr
):
    pid = tl.program_id(0)
    TX: tl.constexpr = 256 // R
    group = pid // (TX + 6)
    rem = pid % (TX + 6)
    if rem < TX:
        job = group * TX + rem
        if LEAD == 4:
            # Consecutive INT8 stripe copies, no quantization in this branch.
            src = Completed.to(tl.pointer_type(tl.uint32))
            dst = Q.to(tl.pointer_type(tl.uint32))
            for n in tl.static_range(3):
                offs = (job * 3 + n) * (R * 32) + tl.arange(0, R * 32)
                tl.store(dst + offs, tl.load(src + offs))
        else:
            _send_values(Completed, Q, T, job, R)
    else:
        slot = group * 6 + rem - TX
        if LEAD == 1:
            slot = (slot % 3) * 256 + slot // 3
        if LEAD == 2:
            # Consume short or invalid tail tasks before the final transfers.
            slot = 767 - slot
        _calc_gate(X, W, S, D, Ends, Tiles, E, Y, slot)


@triton.jit
def _push_scales(A, B):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(B + idx, tl.load(A + idx))


@triton.jit
def _read_code(X, S, Y, T):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Y + i, tl.load(X + i))
    if tl.program_id(0) < 64:
        tl.store(T + i, tl.load(S + i))


def copy_raw(q, s):
    y = torch.empty((65536, 384), device=q.device, dtype=torch.int8)
    t = torch.empty(65536, device=q.device, dtype=torch.float32)
    _read_code[(24576,)](q, s, y, t, num_warps=4)
    return y, t


def expand(codes, scales, index):
    y = torch.empty((32768, 2048), device=codes.device, dtype=torch.int8)
    s = torch.empty(32768, device=scales.device, dtype=torch.float32)
    fanout._fanout[(4096,)](
        codes.view(torch.int32),
        scales,
        index,
        y.view(torch.int32),
        s,
        1,
        512,
        "",
        8,
        num_warps=1,
    )
    return y, s


def run(pair, codes, scales, ids, part, pack=16, walk=0, info=None, retain=False):
    assert (
        codes.shape == (8192, 2048)
        and codes.dtype == torch.int8
        and ids.shape == (4096, 8)
    )
    assert (
        pair.words * 2 >= META + 4 * 33280
        and pack in (0, 2, 4, 8, 16, 32, 64)
        and walk in (0, 1, 2, 3, 4)
    )
    assert (
        scales.numel() == 8192
        and scales.dtype == torch.float32
        and scales.is_contiguous()
    )
    rank = pair.rank
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    sl = slice(4096 * rank, 4096 * (rank + 1))
    opp = slice(4096 * (1 - rank), 4096 * (2 - rank))
    inv, ix, _, (gp, dp) = order.sort(ids, 256, 1, True, 1, True, False)
    _post_plan[(130,)](inv, *gp, view(peer, META, torch.int32), num_warps=2)
    # The independent fanout does not need the inbound addresses.
    x0, s0 = expand(codes[sl], scales[sl], inv)
    pair.fence()
    r, t, u, e = [
        view(own, META + j * 4, torch.int32) for j in (0, 32768, 32896, 33024)
    ]
    x1, s1 = expand(codes[opp], scales[opp], r)
    w, sw = part[:2]
    y0 = torch.empty((32768, 384), device=codes.device, dtype=torch.bfloat16)
    y1 = torch.empty_like(y0)
    p, q = (view(b, PITCH * rank, torch.int8) for b in (peer, own))
    sp, sq = (view(b, 2 * PITCH + 32768 * rank * 4, torch.float32) for b in (peer, own))
    opt = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    k1 = _half_gate[(768,)](x1, w, s1, sw, t, u, e, y1, **opt)
    local = (x0, w, s0, sw, *gp, y0)
    separate = walk >= 3
    compact = (
        torch.empty(32768, device=codes.device, dtype=torch.float32) if separate else sp
    )
    if pack == 0:
        assert walk != 4
        mk._finish_packed[(16384,)](
            y1, p, compact, 2, num_warps=2, enable_fp_fusion=False
        )
        k2 = _half_gate[(768,)](*local, **opt)
    else:
        values = y1
        if walk == 4:
            values = torch.empty_like(y1, dtype=torch.int8)
            mk._finish_packed[(16384,)](
                y1, values, compact, 2, num_warps=2, enable_fp_fusion=False
            )
        k2 = _gate_and_relay[(768 + 32768 // pack,)](
            *local, values, p, compact, pack, walk, **opt
        )
    if separate:
        _push_scales[(128,)](compact, sp, num_warps=2)
    mk._finish_packed[(16384,)](y0, q, sq, 2, num_warps=2, enable_fp_fusion=False)
    pair.fence()
    if info is not None:
        info.update(
            {
                tag: dict(reg=h.n_regs, shared=h.metadata.shared, spills=h.n_spills)
                for tag, h in (("remote", k1), ("local", k2))
            }
        )
    raw = view(own, 0, torch.int8), view(own, 2 * PITCH, torch.float32)
    if retain:
        z, v = copy_raw(*raw)
        return z, v, ix, dp, y0, y1, x0, s0
    return (*raw, ix, dp)
