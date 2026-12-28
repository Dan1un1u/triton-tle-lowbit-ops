"""Can the runtime's asynchronous copy overlap matrix work better than peer stores?

Only two private IPC slots are exposed to the other process. This is not a
Decode implementation and must not be captured. The caller supplies an
already constructed secondary stream on this device. Each slice's source is
fully produced before copying and all copies join before the ordered fence.
"""

import ctypes as C

import torch
import triton
import triton.language as tl
from peer_combine import require
from tp_precision import _zip, _unzip
import tp_float as tf
import seq_interleave as si


@triton.jit
def _stage_packet(
    T,
    W,
    Temp,
    Y,
    Start,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    PACK: tl.constexpr,
    TOKENS: tl.constexpr = 4096,
):
    tl.static_assert(TOKENS == 4096 or (TOKENS == 8192 and PACK))
    n = tl.program_id(0) * G + tl.arange(0, G)
    token = n // (WIDTH // 32)
    group = token * 64 + (Start // 32) + n % (WIDTH // 32)
    idx = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    location = idx + token[:, None] * 14336
    acc = tl.full((G, 32), 0.0, tl.float32)
    for j in tl.static_range(8):
        val = tl.load(T + location + j * 2048).to(tl.float32)
        w = tl.load(W + token * 8 + j)
        acc = acc + val * w[:, None]
    x = acc.to(tl.bfloat16)
    send = n[:, None] * 32 + tl.arange(0, 32)[None, :]
    if PACK:
        a = tl.abs(x.to(tl.float32))
        d = tl.maximum(8, (tl.max(a, 1).to(tl.int32, bitcast=True) >> 23) - 2)
        bias = (d << 23).to(tl.float32, bitcast=True)
        sub = a < bias[:, None]
        raw = (
            (a + tl.where(sub, bias[:, None], 0.0))
            .to(tl.bfloat16)
            .to(tl.uint16, bitcast=True)
            .to(tl.int32)
        )
        exp = (raw >> 7) - d[:, None] + tl.where(sub, 0, 1)
        sign = (x.to(tl.uint16, bitcast=True) >> 8) & 128
        lo = sign.to(tl.int32) | (raw & 127)
        off = Start * (TOKENS // 32 * 41)
        tl.store(Temp + off + send, lo.to(tl.uint8))
        bits = _zip(_zip(exp, G, 32, 2), G, 16, 4)
        h = n[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(Temp + off + WIDTH * TOKENS + h, bits.to(tl.uint8))
        tl.store(Temp + off + WIDTH * (TOKENS + TOKENS // 4) + n, d.to(tl.uint8))
        tl.store(Y + idx, tf._unshift(lo, exp, d))
    else:
        buf = Temp.to(tl.pointer_type(tl.bfloat16))
        tl.store(buf + Start * 4096 + send, x)
        tl.store(Y + idx, x)


@triton.jit
def _unpack_stripes(
    Buf, Y, C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, PACK: tl.constexpr
):
    # 32 groups of 32 values each. Stripe boundaries are all aligned to 1024.
    n = tl.program_id(0)
    loc = n * 1024
    start = tl.where(
        loc < C0 * 4096,
        0,
        tl.where(loc < C1 * 4096, C0, tl.where(loc < C2 * 4096, C1, C2)),
    )
    width = tl.where(
        loc < C0 * 4096,
        C0,
        tl.where(
            loc < C1 * 4096, C1 - C0, tl.where(loc < C2 * 4096, C2 - C1, 2048 - C2)
        ),
    )
    row = n * 32 + tl.arange(0, 32) - start * 128
    t = row // (width // 32)
    c = start // 32 + row % (width // 32)
    idx = (t[:, None] * 64 + c[:, None]) * 32 + tl.arange(0, 32)[None, :]
    send = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    if PACK:
        p = Buf.to(tl.pointer_type(tl.uint8)) + start * 5248
        lo = tl.load(p + send).to(tl.int32)
        j = row[:, None] * 8 + tl.arange(0, 8)[None, :]
        bits = tl.load(p + width * 4096 + j).to(tl.int32)
        exp = _unzip(_unzip(bits, 32, 16, 4), 32, 32, 2)
        d = tl.load(p + width * 5120 + row).to(tl.int32)
        tl.store(Y + idx, tf._unshift(lo, exp, d))
    else:
        tl.store(Y + idx, tl.load(Buf + start * 4096 + send))


def submit(pair, buf, temp, offset, n, stream):
    assert (
        temp.is_contiguous()
        and temp.dtype == torch.uint8
        and temp.device == pair.device
    )
    assert 0 <= offset < offset + n <= temp.numel() <= pair.words * 2
    assert stream.device == temp.device
    require(
        pair.lib.cudaMemcpyAsync(
            C.c_void_p(buf.data_ptr() + offset),
            C.c_void_p(temp.data_ptr() + offset),
            C.c_size_t(n),
            C.c_int(3),
            C.c_void_p(stream.cuda_stream),
        )
    )


def run(
    pair,
    args,
    weights,
    aux,
    widths=(512, 512, 512, 512),
    pack=False,
    serial=False,
    group=32,
    retain=False,
):
    assert (
        1 <= len(widths) <= 4
        and all(v > 0 and v % 256 == 0 for v in widths)
        and sum(widths) == 2048
    )
    assert (
        weights.numel() == 32768
        and weights.is_contiguous()
        and weights.dtype == torch.float32
    )
    assert group in (8, 16, 32, 64, 128)
    stream = torch.cuda.current_stream()
    assert stream.device == pair.device and not torch.cuda.is_current_stream_capturing()
    copy_stream = stream if serial else aux
    own, other = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    stride = 5248 if pack else 8192
    tx = torch.empty(2048 * stride, dtype=torch.uint8, device=pair.device)
    t = torch.empty((32768, 2048), device=pair.device, dtype=torch.bfloat16)
    y = torch.empty((8192, 2048), device=pair.device, dtype=t.dtype)
    local = y.chunk(2)[pair.rank]
    remote = y.chunk(2)[1 - pair.rank]
    mat = (*args[:6], t, *args[6:])
    start = 0
    edges = [2048] * 3
    for i, width in enumerate(widths):
        si._piece[(384 * (width // 256),)](
            *mat, start, width, num_warps=8, num_stages=2, enable_fp_fusion=False
        )
        _stage_packet[(width * 128 // group,)](
            t,
            weights,
            tx,
            local,
            start,
            width,
            group,
            pack,
            num_warps=4,
            enable_fp_fusion=False,
        )
        if not serial:
            copy_stream.wait_stream(stream)
        submit(pair, other, tx, start * stride, width * stride, copy_stream)
        start += width
        if i < 3:
            edges[i] = start
    if not serial:
        stream.wait_stream(copy_stream)
    pair.fence()
    _unpack_stripes[(8192,)](own, remote, *edges, pack, num_warps=4)
    return (y, t) if retain else y
