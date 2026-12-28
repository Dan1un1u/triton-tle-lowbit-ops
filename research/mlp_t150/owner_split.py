"""Regroup work by projected rows before the final row-scale reduction.

Each owner still consumes exactly its own 4096 tokens and 32768 sorted routes.
The sending owner already has the full input and the local weight matrix. It
receives only peer indices and counts. The two grids agree on which rows to
generate locally and which rows to take from the partner, without atomics.

IPC slot (32 MiB per receive slot)
  0..24 MiB: BF16 activation for the partition held by the peer, written by
             exactly one side for each output row and channel.
  24 MiB..: sorted peer routes and 128 end indices.
A first fence makes the route metadata visible, a second one orders activation
writes before the quantizer reads them. The other slot protects historic reads.
"""

import torch
import triton
import triton.language as tl
import mlp_kernels as mk
import order

# Filled only when a diagnostic run requests an in-process copy of the plan.
recorded_plans = None


@triton.jit
def _metadata(R, Ends, P):
    p = P.to(tl.pointer_type(tl.int32)) + 6291456
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    if tl.program_id(0) < 128:
        tl.store(p + idx, tl.load(R + idx))
    else:
        j = tl.arange(0, 128)
        tl.store(p + 32768 + j, tl.load(Ends + j))


@triton.jit
def _sizes(Ends, Inbox, Hot, Plan, MODE: tl.constexpr):
    e = tl.arange(0, 128)
    left = tl.load(Ends + e - 1, e > 0, 0)
    end = tl.load(Ends + e)
    a = end - left
    u = Inbox.to(tl.pointer_type(tl.int32)) + 6291456 + 32768
    right = tl.load(u + e - 1, e > 0, 0)
    top = tl.load(u + e)
    b = top - right
    x = a % 128
    y = b % 128
    fits = (x > 0) & (y > 0) & (x + y <= 128)
    if MODE == 0:
        p = a * 0
        q = b * 0
    elif MODE >= 4 and MODE <= 8:
        # The row floor is 128, the matrix CTA loads a 256x128 twin.
        # Both ranks derive the same decision solely from the two counts.
        u0 = a % 256
        u1 = b % 256
        large = (u0 > 0) & (u1 > 0) & (u0 + u1 <= 256)
        if MODE == 5:
            large = large & (u0 <= 128) & (u1 <= 128)
        if MODE == 6:
            large = large & ((u0 > 128) | (u1 > 128))
        p = tl.where(large, u0, tl.where(fits, x, 0))
        q = tl.where(large, u1, tl.where(fits, y, 0))
        if MODE == 8:
            # A cold expert consumes the entire peer suffix for this partition.
            cold = tl.load(Hot + e) < 0
            p = tl.where(cold, a, p)
            q = tl.where(cold, b, q)
        if MODE == 7:
            # Give away a suffix even when the 128+128 split would not
            # reduce padding, but only for complete expert populations.
            small = (a <= 256) & (b <= 256) & (a + b <= 256)
            p = tl.where(small, a, tl.where(fits, x, 0))
            q = tl.where(small, b, tl.where(fits, y, 0))
    elif MODE == 1:
        p = tl.where(fits, x, 0)
        q = tl.where(fits, y, 0)
    else:
        no_mirror = tl.load(Hot + e) < 0
        if MODE == 2:
            p = tl.where(no_mirror, a, 0)
            q = tl.where(no_mirror, b, 0)
        else:
            p = tl.where(no_mirror, a, tl.where(fits, x, 0))
            q = tl.where(no_mirror, b, tl.where(fits, y, 0))
    prev = tl.cumsum(q, 0) - q
    m0 = (a + q + 255) // 256
    m1 = (a - p + 255) // 256
    count = tl.cumsum(m0 + m1, 0)
    tl.store(Plan + e, prev)
    tl.store(Plan + 128 + e, left)
    tl.store(Plan + 256 + e, a)
    tl.store(Plan + 384 + e, a - p)
    tl.store(Plan + 512 + e, top - q)
    tl.store(Plan + 640 + e, q)
    tl.store(Plan + 768 + e, count)


@triton.jit
def _descriptors(Plan, Tasks):
    e = tl.program_id(0)
    base = tl.load(Plan + 768 + e - 1, e > 0, 0)
    limit = tl.load(Plan + 768 + e)
    for k in range(base, limit, 64):
        i = k + tl.arange(0, 64)
        tl.store(Tasks + i, e, i < limit)


@triton.jit
def _own(X, S, Ids, Inv, Plan, EC, ES):
    row = tl.program_id(0)
    k = tl.arange(0, 512)
    x = tl.load(X + row * 512 + k)
    s = tl.load(S + row)
    for i in tl.static_range(8):
        e = tl.load(Ids + row * 8 + i)
        dest = tl.load(Inv + row * 8 + i) + tl.load(Plan + e)
        tl.store(EC + dest * 512 + k, x)
        tl.store(ES + dest, s)


@triton.jit
def _extra(X, S, Inbox, Plan, EC, ES, B: tl.constexpr, L: tl.constexpr):
    e = tl.program_id(0) // L
    lane = tl.program_id(0) % L
    b = tl.load(Plan + 640 + e)
    if lane * B < b:
        first = tl.load(Plan + e) + tl.load(Plan + 128 + e) + tl.load(Plan + 256 + e)
        off = tl.load(Plan + 512 + e)
        rp = Inbox.to(tl.pointer_type(tl.int32)) + 6291456
        k = tl.arange(0, 512)
        for j in range(lane * B, b, B * L):
            i = j + tl.arange(0, B)
            token = tl.load(rp + off + i, i < b, 0) // 8
            dst = first + i
            x = tl.load(X + token[:, None] * 512 + k[None, :])
            s = tl.load(S + token)
            tl.store(EC + dst[:, None] * 512 + k[None, :], x, (i < b)[:, None])
            tl.store(ES + dst, s, i < b)


@triton.jit
def _tile(X, W, S, D, e, local, lo, n, a, j, remote, Dest, Peer, col, M: tl.constexpr):
    row = tl.minimum(lo, 65536 - M)
    y = mk._dot_twins(X, W, S, D, e, row, col, M, 64, 2, 65536)
    rel = row - lo + j + tl.arange(0, M)
    dst = (local + rel)[:, None] * 384 + (col * 128 + tl.arange(0, 128))[None, :]
    good = (rel >= j) & (rel < n)
    tl.store(Dest + dst, y, (good & (rel < a))[:, None])
    if (j + M > a) & (n > a):
        pos = (remote + rel - a)[:, None] * 384 + (col * 128 + tl.arange(0, 128))[
            None, :
        ]
        tl.store(Peer + pos, y, (good & (rel >= a))[:, None])


@triton.jit
def _owner_gate(
    X, S, W, WS, W2, WS2, Hot, Plan, Tasks, Y, Inbox, P, REVERSE: tl.constexpr
):
    pid = tl.program_id(0)
    tile = pid // 3
    count = tl.load(Plan + 895)
    if tile < count:
        e = tl.load(Tasks + tile)
        left = tl.load(Plan + 768 + e - 1, e > 0, 0)
        lane = tile - left
        a = tl.load(Plan + 256 + e)
        local = tl.load(Plan + 128 + e)
        other = tl.load(Plan + 384 + e)
        m = (other + 255) // 256
        own = a + tl.load(Plan + 640 + e)
        second = (lane % 2 == 1) & (lane < m * 2)
        if second:
            dest = Inbox
            w = W2
            ws = WS2
            lookup = tl.load(Hot + e)
            size = other
        else:
            dest = Y
            w = W
            ws = WS
            lookup = e
            size = own
        j = tl.where(lane < 2 * m, lane // 2, lane - m)
        if REVERSE:
            j = (size + 255) // 256 - 1 - j
        j = j * 256
        lo = local + tl.load(Plan + e) + j
        it = tl.load(Plan + 512 + e)
        if size - j <= 128:
            _tile(X, w, S, ws, lookup, local, lo, size, a, j, it, dest, P, pid % 3, 128)
        else:
            _tile(X, w, S, ws, lookup, local, lo, size, a, j, it, dest, P, pid % 3, 256)


@triton.jit
def _restore(P, Y):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Y + i, tl.load(P + i))


def run(
    pair,
    codes,
    scales,
    ids,
    part0,
    part1,
    hot,
    mode=1,
    reverse=False,
    retain=False,
    info=None,
    pre=None,
    audit=False,
    scatter=None,
):
    assert codes.shape == (8192, 2048) and ids.shape == (4096, 8)
    assert ids.dtype == torch.int32 and hot.numel() == 128 and hot.dtype == torch.int32
    assert pair.words * 2 >= 24 * 2**20 + 4 * (32768 + 128)
    rank = pair.rank
    sl = slice(4096 * rank, 4096 * (rank + 1))
    peer = slice(4096 * (1 - rank), 4096 * (2 - rank))
    o, p = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    inv, ix, _, (gp, dp) = (
        order.sort(ids, 256, 1, True, 1, True, False) if pre is None else pre
    )
    _metadata[(129,)](ix, gp[0], p, num_warps=2)
    pair.fence()
    dev = codes.device
    plan = torch.empty((7, 128), device=dev, dtype=torch.int32)
    tasks = torch.empty(640, device=dev, dtype=torch.int32)
    ec = torch.empty((65536, 2048), device=dev, dtype=torch.int8)
    es = torch.empty((65536,), device=dev, dtype=torch.float32)
    y = torch.empty((32768, 384), device=dev, dtype=torch.bfloat16)
    q = torch.empty((65536, 384), device=dev, dtype=torch.int8)
    t = torch.empty(65536, device=dev, dtype=torch.float32)
    _sizes[(1,)](gp[0], o, hot, plan, mode, num_warps=2)
    _descriptors[(128,)](plan, tasks, num_warps=1)
    if recorded_plans is not None:
        recorded_plans.append(plan)
    if scatter is not None:
        import owner_balance

        owner_balance.apply(rank, codes, scales, ids, inv, plan, o, ec, es, scatter)
    else:
        _own[(4096,)](
            codes[sl].view(torch.int32),
            scales[sl],
            ids,
            inv,
            plan,
            ec.view(torch.int32),
            es,
            num_warps=1,
        )
        _extra[(128 * 8,)](
            codes[peer].view(torch.int32),
            scales[peer],
            o,
            plan,
            ec.view(torch.int32),
            es,
            4,
            8,
            num_warps=4,
        )
    k = _owner_gate[(640 * 3,)](
        ec,
        es,
        *part0[:2],
        *part1[:2],
        hot,
        plan,
        tasks,
        y,
        o,
        p,
        reverse,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    pair.fence()
    for j, x in enumerate((y, o) if rank == 0 else (o, y)):
        mk._finish_packed[(16384,)](
            x, q[j * 32768 :], t[j * 32768 :], 2, num_warps=2, enable_fp_fusion=False
        )
    if info is not None:
        info.update(reg=k.n_regs, spill=k.n_spills, smem=k.metadata.shared)
    if retain:
        r = torch.empty_like(y)
        _restore[(12288,)](o, r, num_warps=4)
        result = torch.cat((y, r) if rank == 0 else (r, y)), q, t, ix, dp, plan
        if audit:
            expert = ids.reshape(-1).index_select(0, ix.long()).long()
            rows = torch.arange(32768, device=dev) + plan[0].index_select(0, expert)
            return (*result, ec.index_select(0, rows), es.index_select(0, rows))
        return result
    return q, t, ix, dp
