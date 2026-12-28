"""Stable sharded counting sort of 128 expert IDs for the full 65,536 routes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _bins(
    IDS,
    Counts,
    Sorted,
    Local,
    B: tl.constexpr,
    SORT: tl.constexpr,
    REPLICAS: tl.constexpr,
):
    p = tl.program_id(0)
    slots = tl.arange(0, B)
    i = p * B + slots
    v = tl.load(IDS + i).to(tl.int32)
    if REPLICAS == 1:
        c = tl.histogram(v, 128)
    else:
        h = tl.histogram(v * REPLICAS + (slots % REPLICAS), 128 * REPLICAS)
        c = tl.sum(tl.reshape(h, (128, REPLICAS)), 1)
    e = tl.arange(0, 128)
    tl.store(Counts + p * 128 + e, c)
    if SORT:
        keys = tl.sort(v * B + slots)
        tl.store(Sorted + i, keys)
        before = tl.cumsum(c, 0) - c
        tl.store(Local + p * 128 + e, before)


@triton.jit
def _carry(Counts, Prefix, Totals, G: tl.constexpr):
    e = tl.program_id(0)
    i = tl.arange(0, G)
    off = i * 128 + e
    x = tl.load(Counts + off)
    s = tl.cumsum(x, 0)
    tl.store(Prefix + off, s - x)
    tl.store(Totals + e, tl.sum(x, 0))


@triton.jit
def _write_owners(P, T, e, MAX: tl.constexpr):
    start = tl.load(P + e - 1, e > 0, 0)
    stop = tl.load(P + e, e < 128, MAX)
    for t in range(start, stop, 64):
        j = t + tl.arange(0, 64)
        tl.store(T + j, e, j < stop)


@triton.jit
def _rewrite(
    Totals,
    Prefix,
    Local,
    Sorted,
    IDS,
    Inv,
    Routes,
    Gate,
    Down,
    GO,
    DO,
    B: tl.constexpr,
    SORT: tl.constexpr,
    PLAN: tl.constexpr,
    SHARE: tl.constexpr,
    TOTAL: tl.constexpr = 65536,
):
    p = tl.program_id(0)
    n = tl.arange(0, B)
    entry = p * B + n
    if SORT:
        val = tl.load(Sorted + entry)
        origin = p * B + val % B
        expert = val // B
        offset = (
            tl.load(Prefix + p * 128 + expert) + n - tl.load(Local + p * 128 + expert)
        )
    else:
        origin = entry
        expert = tl.load(IDS + entry)
        offset = tl.atomic_add(Prefix + p * 128 + expert, 1, sem="relaxed")
    before = tl.load(Totals + expert - 1, expert > 0, 0)
    dest = offset + before
    tl.store(Routes + dest, origin)
    tl.store(Inv + origin, dest)
    if PLAN:
        for e in range(p, 129, TOTAL // B):
            _write_owners(Gate, GO, e, TOTAL // 256 + 127)
            if not SHARE:
                _write_owners(Down, DO, e, TOTAL // 128 + 127)


@triton.jit
def _prefix(Counts, Ends, Gate, Down, SHARE: tl.constexpr):
    j = tl.arange(0, 128)
    x = tl.load(Counts + j)
    y = tl.cumsum(x, 0)
    tl.store(Ends + j, y)
    u = tl.cumsum((x + 255) // 256, 0)
    tl.store(Gate + j, u)
    if not SHARE:
        tl.store(Down + j, tl.cumsum((x + 127) // 128, 0))


def sort(ids, b=256, warps=2, ordered=True, replicas=1, plan=False, shared=False):
    assert plan or not shared
    rows = ids.numel()
    assert (
        rows in (32768, 65536)
        and rows % b == 0
        and ids.dtype == torch.int32
        and ids.is_contiguous()
    )

    def make(n):
        return torch.empty(n, dtype=torch.int32, device=ids.device)

    g = rows // b
    bins = make(g * 128)
    totals = make(128)
    carry = make(g * 128)
    loc = make(g * 128)
    sorted_keys = make(rows)
    ends = make(128)
    gate = make(128)
    down = gate if shared else make(128)
    inv = make(rows)
    routes = make(rows)
    _bins[(g,)](ids, bins, sorted_keys, loc, b, ordered, replicas, num_warps=warps)
    _carry[(128,)](bins, carry, totals, g, num_warps=1)
    _prefix[(1,)](totals, ends, gate, down, shared, num_warps=1)
    go = make(rows // 256 + 127) if plan else gate
    do = go if shared else (make(rows // 128 + 127) if plan else down)
    _rewrite[(g,)](
        ends,
        carry,
        loc,
        sorted_keys,
        ids,
        inv,
        routes,
        gate,
        down,
        go,
        do,
        b,
        ordered,
        plan,
        shared,
        rows,
        num_warps=warps,
    )
    if plan:
        return inv, routes, totals, ((ends, gate, go), (ends, down, do))
    return inv, routes, totals, (ends, gate, down)
