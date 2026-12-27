"""Separate cache layout from BF16 matrix arithmetic and reduction order."""

import torch
import triton
import triton.language as tl
from router_split import _router_select


def pack(weight, mode):
    if mode == 0:
        return weight
    if mode == 1:
        return weight.reshape(128, 16, 128).transpose(0, 1).contiguous()
    if mode == 2:
        return weight.t().contiguous()
    raise ValueError(mode)


@triton.jit
def _project_tiles(
    X,
    W,
    Y,
    BN: tl.constexpr,
    MODE: tl.constexpr,
    ROWX: tl.constexpr,
    BLOCK: tl.constexpr,
    PID: tl.constexpr,
    DELI: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // (2048 // BN)
    if PID:
        s = pid % 16
        base = (pid // 16) % (128 // BN) * BN
    else:
        s = pid // (128 // BN) % 16
        base = pid % (128 // BN) * BN
    n = base + tl.arange(0, BN)
    k = tl.arange(0, 128)
    if MODE == 0:
        if BLOCK:
            p = tl.make_block_ptr(
                W, (128, 2048), (2048, 1), (base, s * 128), (BN, 128), (1, 0)
            )
            w = tl.load(p)
        else:
            w = tl.load(W + n[:, None] * 2048 + s * 128 + k[None, :])
    elif MODE == 1:
        if BLOCK:
            p = tl.make_block_ptr(
                W + s * 16384, (128, 128), (128, 1), (base, 0), (BN, 128), (1, 0)
            )
            w = tl.load(p)
        else:
            w = tl.load(W + s * 16384 + n[:, None] * 128 + k[None, :])
    else:
        w = tl.load(W + s * 16384 + n[:, None] + k[None, :] * 128)
    x = tl.load(X + row * 2048 + s * 128 + k)
    if ROWX:
        mat = tl.dot(
            tl.broadcast_to(x[None, :], 16, 128), tl.trans(w), out_dtype=tl.float32
        )
        z = tl.trans(mat)
    else:
        z = tl.dot(w, tl.broadcast_to(x[:, None], 128, 16), out_dtype=tl.float32)
    j = tl.arange(0, 16)
    if DELI:
        # No reduction semantics. Replicas all contain the same dot product.
        t = tl.max(z, 1)
        tl.store(Y + row * 2048 + s * 128 + n, t)
    else:
        tl.store(Y + row * 2048 + s * 128 + n[:, None] + j[None, :], z, j[None, :] == 0)


def project(
    x, w, mode=1, bn=16, row=False, block=False, pid=False, deli=False, warps=1
):
    a = torch.empty((len(x), 16, 128), device=x.device, dtype=torch.float32)
    _project_tiles[(len(x) * 2048 // bn,)](
        x,
        w,
        a,
        bn,
        mode,
        row,
        block,
        pid,
        deli,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return a


def joint(x, w, *cfg):
    a = project(x, w, *cfg)
    y = torch.empty((1, 128), dtype=x.dtype, device=x.device)
    p = torch.empty((1, 8), dtype=torch.float32, device=x.device)
    ids = torch.empty_like(p, dtype=torch.int32)
    _router_select[(1,)](a, y, p, ids, num_warps=1, enable_fp_fusion=False)
    return y, p, ids
