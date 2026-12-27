"""Change the split between the first and final column stripes at fixed arithmetic.

The first block of Q columns must precede any read of that block. The second
launch mixes independent columns with sends. Headers may travel with data or
via a later all-gather. Data/scale ownership and round points stay unchanged.
"""

import torch
import triton
import triton.language as tl
import seq_interleave as si
import seq_push as push
import seq_shard


@triton.jit
def _wave(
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
    COLS: tl.constexpr,
    G: tl.constexpr,
    DIRECT: tl.constexpr,
    CLUSTER: tl.constexpr,
):
    pid = tl.program_id(0)
    TX: tl.constexpr = COLS // G
    MAT: tl.constexpr = 3 * ((2048 - COLS) // 256)
    n = pid // ((TX + MAT) * CLUSTER)
    lane = pid % ((TX + MAT) * CLUSTER)
    if lane < TX * CLUSTER:
        job = n * (TX * CLUSTER) + lane
        if DIRECT:
            header = P.to(tl.pointer_type(tl.uint8)) + 8388608
        else:
            header = H
        si._reduce_send(T, W, header, P, Y, job, 0, COLS, G, True)
    else:
        job = n * (MAT * CLUSTER) + lane - TX * CLUSTER
        si._col(X, A, B, S, D, R, T, Ends, Tiles, Lookup, job, COLS, 2048 - COLS)


@triton.jit
def _flush(T, W, H, P, Y, COLS: tl.constexpr, R: tl.constexpr, DIRECT: tl.constexpr):
    if DIRECT:
        header = P.to(tl.pointer_type(tl.uint8)) + 8388608
    else:
        header = H
    si._reduce_send(T, W, header, P, Y, tl.program_id(0), COLS, 2048 - COLS, R, True)


def run(
    pair,
    args,
    w,
    width=1280,
    g=128,
    direct=1,
    drain=16,
    cluster=1,
    info=None,
    retain=False,
):
    x, a, b, s, d, r, ends, tiles, lookup = args
    assert width in (768, 1024, 1280, 1536, 1792) and g in (64, 128, 256)
    assert direct in (0, 1) and drain in (8, 16, 32, 64) and cluster in (1, 2, 4, 8)
    assert lookup.numel() == 383 and x.shape == (65536, 384) and r.numel() == 32768
    assert (
        pair.words * 2 >= 10747904
        and w.is_contiguous()
        and w.numel() == 32768
        and w.dtype == torch.float32
    )
    rank = pair.rank
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=x.device, dtype=torch.bfloat16)
    t = torch.empty((32768, 2048), device=x.device, dtype=out.dtype)
    local = out[rank * 4096 : (rank + 1) * 4096]
    remote = out[(1 - rank) * 4096 : (2 - rank) * 4096]
    h = (
        torch.empty(2359296, device=x.device, dtype=torch.uint8)
        if not direct
        else local
    )
    mat_args = (x, a, b, s, d, r, t, ends, tiles, lookup)
    tx_args = (w, h, peer, local)
    count = 384 * (width // 256)
    compute = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)
    f = si._piece[(count,)](*mat_args, 0, width, **compute)
    mixed = (width // g + 3 * ((2048 - width) // 256)) * 128
    v = _wave[(mixed,)](*mat_args, *tx_args, width, g, direct, cluster, **compute)
    z = _flush[(4096 * (2048 - width) // (32 * drain),)](
        t, *tx_args, width, drain, direct, num_warps=4, enable_fp_fusion=False
    )
    if direct:
        pair.fence()
        push._inflate_one[(8192,)](own, remote, remote, 32, 0, num_warps=4)
    else:
        both = seq_shard.gather(h, pair.group)
        push._inflate_one[(8192,)](
            own, both.view(2, -1)[1 - rank], remote, 32, 1, num_warps=4
        )
    if info is not None:
        for k, jit in (("piece", f), ("flush", z), ("wave", v)):
            info[k] = dict(
                reg=jit.n_regs, spill=jit.n_spills, shared=jit.metadata.shared
            )
    return (out, t) if retain else out


def best(pair, args, w, retain=False):
    """Fix a conservative split before whole-model measurements. No input-dependent tuning."""
    return run(pair, args, w, 1536, 128, 1, 16, 1, retain=retain)
