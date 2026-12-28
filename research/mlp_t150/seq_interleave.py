"""Pipeline across independent Down columns. Every launch reads only finished columns.

For each channel stripe, issue its scatter first. In the next kernel the old stripe
is consumed in full by disjoint writers. There is no waiting for a sibling CTA.
After the last stripe, a header collective orders peer reads as in seq_push.
This experiment must keep the two slots private to the active pair of ranks.
"""

import torch
import triton
import triton.language as tl
import seq_joint as sj
import seq_push as push
import tp_float as tf
from tp_precision import _zip
import seq_shard


@triton.jit
def _col(
    X,
    A,
    B,
    S,
    D,
    R,
    T,
    Ends,
    Tiles,
    Lookup,
    job,
    offset,
    WIDTH: tl.constexpr,
    MATH: tl.constexpr = 4,
):
    tile = job // (WIDTH // 256)
    col = offset + (job % (WIDTH // 256)) * 256
    e = tl.load(Lookup + tile, tile < 383, 128)
    if e < 128:
        base = tl.load(Ends + e - 1, e > 0, 0)
        off = tl.load(Tiles + e - 1, e > 0, 0)
        lo = base + (tile - off) * 128
        hi = tl.load(Ends + e)
        if hi - lo <= 64:
            sj._tile(X, A, B, S, D, R, T, e, lo, hi, col, 64, 256, 64, MATH)
        else:
            sj._tile(X, A, B, S, D, R, T, e, lo, hi, col, 128, 256, 64, MATH)


@triton.jit
def _reduce_send(
    X,
    W,
    H,
    P,
    Y,
    job,
    offset,
    WIDTH: tl.constexpr,
    R: tl.constexpr,
    LOCAL: tl.constexpr,
):
    g = job * R + tl.arange(0, R)
    t = g // (WIDTH // 32)
    row = t * 64 + ((offset // 32) + g % (WIDTH // 32))
    i = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    off = i + t[:, None] * 14336
    acc = tl.full((R, 32), 0.0, tl.float32)
    for k in tl.static_range(8):
        v = tl.load(X + off + 2048 * k).to(tl.float32)
        w = tl.load(W + 8 * t + k)
        acc = v * w[:, None] + acc
    val = acc.to(tl.bfloat16)
    a = tl.abs(val.to(tl.float32))
    d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
    f = (d << 23).to(tl.float32, bitcast=True)
    sub = a < f[:, None]
    aligned = (a + tl.where(sub, f[:, None], 0.0)).to(tl.bfloat16)
    raw = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
    exp = (raw >> 7) - d[:, None] + tl.where(sub, 0, 1)
    sign = (val.to(tl.uint16, bitcast=True).to(tl.int32) >> 8) & 128
    lo = sign | (raw & 127)
    peer = P.to(tl.pointer_type(tl.uint8))
    tl.store(peer + i, lo.to(tl.uint8))
    bits = _zip(_zip(exp, R, 32, 2), R, 16, 4)
    j = row[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(H + j, bits.to(tl.uint8))
    tl.store(H + 2097152 + row, d.to(tl.uint8))
    if LOCAL:
        tl.store(Y + i, tf._unshift(lo, exp, d))


@triton.jit
def _piece(
    X,
    A,
    B,
    S,
    D,
    R,
    T,
    Ends,
    Tiles,
    Lookup,
    offset,
    WIDTH: tl.constexpr,
    MATH: tl.constexpr = 4,
):
    _col(
        X, A, B, S, D, R, T, Ends, Tiles, Lookup, tl.program_id(0), offset, WIDTH, MATH
    )


@triton.jit
def _drain(T, W, H, P, Y, offset, WIDTH: tl.constexpr, G: tl.constexpr):
    _reduce_send(T, W, H, P, Y, tl.program_id(0), offset, WIDTH, G, True)


@triton.jit
def _weave(
    X,
    A,
    B,
    S,
    D,
    R,
    T,
    Ends,
    Tiles,
    Lookup,
    W,
    H,
    P,
    Y,
    offset,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    MODE: tl.constexpr,
    CLUSTER: tl.constexpr,
):
    pid = tl.program_id(0)
    # Per 256 channels we need at most 383 compute tasks and 32768/G sending tasks.
    # A group of 128 stripes of send tasks per unit matches three groups for compute.
    TRANSFERS: tl.constexpr = 256 // G
    if MODE == 1:
        tile = pid // ((TRANSFERS + 3) * CLUSTER)
        lane = pid % ((TRANSFERS + 3) * CLUSTER)
        if lane < TRANSFERS * CLUSTER:
            job = tile * (TRANSFERS * CLUSTER) + lane
            _reduce_send(T, W, H, P, Y, job, offset - WIDTH, WIDTH, G, True)
        else:
            job = tile * (3 * CLUSTER) + (lane - TRANSFERS * CLUSTER)
            _col(X, A, B, S, D, R, T, Ends, Tiles, Lookup, job, offset, WIDTH)
    elif MODE == 2:
        if pid < TRANSFERS * 128 * (WIDTH // 256):
            _reduce_send(T, W, H, P, Y, pid, offset - WIDTH, WIDTH, G, True)
        if pid < 384 * (WIDTH // 256):
            _col(X, A, B, S, D, R, T, Ends, Tiles, Lookup, pid, offset, WIDTH)
    elif MODE == 3:
        if pid < 384 * (WIDTH // 256):
            _col(X, A, B, S, D, R, T, Ends, Tiles, Lookup, pid, offset, WIDTH)
        if pid < TRANSFERS * 128 * (WIDTH // 256):
            _reduce_send(T, W, H, P, Y, pid, offset - WIDTH, WIDTH, G, True)


def run(
    pair,
    args,
    w,
    width=512,
    g=64,
    mode=1,
    cluster=1,
    drain_g=None,
    info=None,
    retain=False,
):
    assert width in (256, 512, 1024, 2048) and g in (8, 16, 32, 64, 128, 256)
    assert cluster in (1, 2, 4, 8, 16, 32, 64, 128) and mode in (0, 1, 2, 3)
    x, a, b, s, d, r, ends, tiles, lookup = args
    assert lookup.numel() == 383 and x.shape == (65536, 384) and r.numel() == 32768
    rank = pair.rank
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=x.device, dtype=torch.bfloat16)
    t = torch.empty((32768, 2048), device=x.device, dtype=out.dtype)
    local = out[rank * 4096 : (rank + 1) * 4096]
    remote = out[(1 - rank) * 4096 : (2 - rank) * 4096]
    h = torch.empty(2359296, device=x.device, dtype=torch.uint8)
    down_args = (x, a, b, s, d, r, t, ends, tiles, lookup)
    tx_args = (w, h, peer, local)
    a_count = 384 * (width // 256)
    t_count = 4096 * width // (32 * g)
    compute = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    drain_g = g if drain_g is None else drain_g
    assert drain_g in (8, 16, 32, 64, 128, 256)
    drain_count = 4096 * width // (32 * drain_g)
    tx = dict(num_warps=4 if drain_g <= 128 else 8, enable_fp_fusion=False)
    if mode == 0:
        for pos in range(0, 2048, width):
            f = _piece[(a_count,)](*down_args, pos, width, **compute)
            h1 = _drain[(drain_count,)](t, *tx_args, pos, width, drain_g, **tx)
    else:
        f = _piece[(a_count,)](*down_args, 0, width, **compute)
        size = a_count + t_count if mode == 1 else max(a_count, t_count)
        for pos in range(width, 2048, width):
            v = _weave[(size,)](
                *down_args, *tx_args, pos, width, g, mode, cluster, **compute
            )
        h1 = _drain[(drain_count,)](t, *tx_args, 2048 - width, width, drain_g, **tx)
    both = seq_shard.gather(h, pair.group)
    push._inflate_one[(8192,)](
        own, both.view(2, -1)[1 - rank], remote, 32, 1, num_warps=4
    )
    if info is not None:
        for k, jit in (
            ("piece", f),
            ("drain", h1),
            ("weave", v if mode and width < 2048 else None),
        ):
            if jit is not None:
                info[k] = dict(
                    reg=jit.n_regs, spill=jit.n_spills, shared=jit.metadata.shared
                )
    return (out, t) if retain else out
