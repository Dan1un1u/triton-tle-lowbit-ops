"""Routing-aware row sizes under two independent W8A8 partitions per token."""

import triton
import triton.language as tl
import seq_shard as ss


@triton.jit
def _piece(X, W, XS, WS, Y, e, lo, hi, col, part, M: tl.constexpr, SMALL: tl.constexpr):
    if SMALL and hi - lo <= 64:
        ss._gate(X, W, XS, WS, Y, e, lo, hi, col, part, 64)
    else:
        ss._gate(X, W, XS, WS, Y, e, lo, hi, col, part, M)


@triton.jit
def _scheduled(
    X,
    W0,
    W1,
    XS,
    WS0,
    WS1,
    Ends,
    Tiles,
    Lookup,
    Y,
    M: tl.constexpr,
    POLICY: tl.constexpr,
    ORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER == 1:
        part = pid // (tl.num_programs(0) // 2)
        tile = pid // 3 % (tl.num_programs(0) // 6)
        col = pid % 3
    else:
        tile = pid // 6
        if ORDER == 2:
            part = pid % 2
            col = (pid // 2) % 3
        else:
            part = (pid // 3) % 2
            col = pid % 3
    if part == 0:
        W = W0
        WS = WS0
    else:
        W = W1
        WS = WS1
    e = tl.load(Lookup + tile)
    if e < 128:
        base = tl.load(Ends + e - 1, e > 0, 0)
        hi = tl.load(Ends + e)
        offset = tl.load(Tiles + e - 1, e > 0, 0)
        lo = base + (tile - offset) * M
        # POLICY 0..2 use one grid. 3,4 use a separate short-tail grid.
        if POLICY == 3:
            if hi - lo > M // 2:
                ss._gate(X, W, XS, WS, Y, e, lo, hi, col, part, M)
        elif POLICY == 4 or POLICY == 5:
            if hi - lo <= M // 2:
                _piece(X, W, XS, WS, Y, e, lo, hi, col, part, M // 2, POLICY == 5)
        elif POLICY == 0:
            ss._gate(X, W, XS, WS, Y, e, lo, hi, col, part, M)
        elif hi - lo <= M // 2:
            _piece(X, W, XS, WS, Y, e, lo, hi, col, part, M // 2, POLICY == 2)
        else:
            ss._gate(X, W, XS, WS, Y, e, lo, hi, col, part, M)
