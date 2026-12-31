"""Can TP transport be hidden directly in the producer after token ownership?

This experiment is local to two ranks using private two-slot IPC allocations.
Each producer has exactly one writer per byte. Every read follows the ordered
one-element collective. An IPC slot cannot be reused until after the next
collective. Only for one pair of ranks on the same physical device.
"""

import torch
import triton
import triton.language as tl

import tp_codec as tc
import tp_float as tf
from tp_precision import _zip


@triton.jit
def _emit(T, ix, row, lo, ex, d, R: tl.constexpr):
    u = T.to(tl.pointer_type(tl.uint8))
    tl.store(u + ix, lo.to(tl.uint8))
    pair = _zip(ex, R, 32, 2)
    z = _zip(pair, R, 16, 4)
    j = row[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(u + 8388608 + j, z.to(tl.uint8))
    tl.store(u + 10485760 + row, d.to(tl.uint8))


@triton.jit
def _send(
    X, W, L, P, Y, R: tl.constexpr, DIRECT: tl.constexpr, SPLIT: tl.constexpr = 0
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    v = tc._local(X, W, i, R, 32, True)
    a = tl.abs(v.to(tl.float32))
    d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
    bias = (d << 23).to(tl.float32, bitcast=True)
    sub = a < bias[:, None]
    aligned = (a + tl.where(sub, bias[:, None], 0.0)).to(tl.bfloat16)
    raw = aligned.to(tl.uint16, bitcast=True).to(tl.int32)
    exp = (raw >> 7) - d[:, None] + tl.where(sub, 0, 1)
    sign = (v.to(tl.uint16, bitcast=True).to(tl.int32) >> 8) & 128
    lo = sign | (raw & 127)
    if SPLIT:
        u = P.to(tl.pointer_type(tl.uint8))
        tl.store(u + i, lo.to(tl.uint8))
        bits = _zip(_zip(exp, R, 32, 2), R, 16, 4)
        j = row[:, None] * 8 + tl.arange(0, 8)[None, :]
        if SPLIT == 1:
            tl.store(L + j, bits.to(tl.uint8))
            tl.store(L + 2097152 + row, d.to(tl.uint8))
        else:
            tl.store(u + 8388608 + j, bits.to(tl.uint8))
            tl.store(L + row, d.to(tl.uint8))
    else:
        _emit(P, i, row, lo, exp, d, R)
    if DIRECT:
        tl.store(Y + i, tf._unshift(lo, exp, d))
    else:
        _emit(L, i, row, lo, exp, d, R)


@triton.jit
def _inflate_one(Buf, H, Y, R: tl.constexpr, SPLIT: tl.constexpr = 0):
    p = Buf.to(tl.pointer_type(tl.uint8))
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    lo = tl.load(p + i).to(tl.int32)
    j = row[:, None] * 8 + tl.arange(0, 8)[None, :]
    if SPLIT == 1:
        bits = tl.load(H + j).to(tl.int32)
    else:
        bits = tl.load(p + 8388608 + j).to(tl.int32)
    pair = tl.join(bits & 15, bits >> 4)
    half = tl.reshape(pair, (R, 16))
    exp = tl.reshape(tl.join(half & 3, half >> 2), (R, 32))
    if SPLIT == 1:
        d = tl.load(H + 2097152 + row).to(tl.int32)
    elif SPLIT == 2:
        d = tl.load(H + row).to(tl.int32)
    else:
        d = tl.load(p + 10485760 + row).to(tl.int32)
    tl.store(Y + i, tf._unshift(lo, exp, d))


def run(pair, y, w, mode="direct", b=512, warps=4):
    import peer_combine as pc

    rank = pair.rank
    assert mode in ("direct", "dual", "pull", "high", "exp")
    assert pair.words * 2 >= 2 * 10747904
    assert y.is_contiguous() and y.dtype == torch.bfloat16 and y.shape == (32768, 2048)
    assert w.is_contiguous() and w.dtype == torch.float32 and w.numel() == 32768
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=y.device, dtype=y.dtype)
    local = out[4096 * rank : 4096 * (rank + 1)]
    remote = out[4096 * (1 - rank) : 4096 * (2 - rank)]
    duplicate = pc.Buffer(own.value + 10747904, own.device)
    target = own if mode == "pull" else peer
    if mode in ("high", "exp"):
        import seq_shard

        split = 1 if mode == "high" else 2
        h = torch.empty(
            2359296 if split == 1 else 262144, device=y.device, dtype=torch.uint8
        )
        _send[(8388608 // b,)](
            y,
            w,
            h,
            peer,
            local,
            b // 32,
            True,
            split,
            num_warps=warps,
            enable_fp_fusion=False,
        )
        both = seq_shard.gather(h, pair.group)
        other = both.view(2, -1)[1 - rank]
        _inflate_one[(8192,)](own, other, remote, 32, split, num_warps=4)
        return out
    _send[(8388608 // b,)](
        y,
        w,
        duplicate,
        target,
        local,
        b // 32,
        mode != "dual",
        num_warps=warps,
        enable_fp_fusion=False,
    )
    pair.fence()
    if mode == "dual":
        _inflate_one[(8192,)](duplicate, local, local, 32, num_warps=4)
    _inflate_one[(8192,)](
        peer if mode == "pull" else own, remote, remote, 32, num_warps=4
    )
    return out
