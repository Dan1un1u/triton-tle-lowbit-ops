"""Separate compute and peer copy for the unmirrored TP path.

The only sender writes into a dedicated buffer for the paired process, and
we wait for both directions before consuming the local copy. No distributed
resources outside the process group are touched. No graph capture allowed.
"""

import torch
import triton
import triton.language as tl
from seq_copy import submit, _stage_packet
from tp_concurrent import _column
from tp_float import _unshift
from tp_precision import _unzip


@triton.jit
def _next_columns(X, W, S, SW, R, T, Ends, Tiles, Lookup, Begin, WIDTH: tl.constexpr):
    _column(X, W, S, SW, R, T, Ends, Tiles, Lookup, tl.program_id(0), Begin, WIDTH)


@triton.jit
def _staged_finish(Buf, Y, Widths: tl.constexpr, R: tl.constexpr):
    full = tl.program_id(0) * R
    start = 0
    width = Widths[0]
    for j in tl.static_range(1, len(Widths)):
        edge = 0
        for i in tl.static_range(j):
            edge += Widths[i]
        start = tl.where(full >= edge * 256, edge, start)
        width = tl.where(full >= edge * 256, Widths[j], width)
    n = full + tl.arange(0, R) - start * 256
    dst = (n // (width // 32)) * 64 + start // 32 + n % (width // 32)
    cols = tl.arange(0, 32)
    idx = dst[:, None] * 32 + cols[None, :]
    local = tl.load(Y + idx).to(tl.float32)
    p = Buf.to(tl.pointer_type(tl.uint8)) + start * 10496
    lo = tl.load(p + n[:, None] * 32 + cols[None, :]).to(tl.int32)
    bits = tl.load(p + width * 8192 + n[:, None] * 8 + tl.arange(0, 8)[None, :]).to(
        tl.int32
    )
    exp = _unzip(_unzip(bits, R, 16, 4), R, 32, 2)
    d = tl.load(p + width * 10240 + n).to(tl.int32)
    tl.store(Y + idx, local + _unshift(lo, exp, d))


def run(pair, args, w, config, aux, retain=False, info=None):
    digits, serial, pack, read = config
    widths = tuple(int(z) * 256 for z in digits)
    assert sum(widths) == 2048 and min(widths) > 0 and serial in (0, 1)
    assert pack in (8, 16, 32, 64) and read in (8, 16, 32, 64)
    assert w.is_contiguous() and w.numel() == 65536 and w.dtype == torch.float32
    assert args[-1].numel() == 383 and pair.words * 2 >= 21495808
    own, remote = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    stream = torch.cuda.current_stream()
    assert stream.device == pair.device and not torch.cuda.is_current_stream_capturing()
    transfer = stream if serial else aux
    y = torch.empty((8192, 2048), device=w.device, dtype=torch.bfloat16)
    t = torch.empty((65536, 2048), device=w.device, dtype=y.dtype)
    buf = torch.empty((21495808,), device=w.device, dtype=torch.uint8)
    mat = (*args[:5], t, *args[5:])
    start = 0
    ops = []
    for width in widths:
        ops.append(
            _next_columns[(383 * (width // 256),)](
                *mat, start, width, num_warps=16, num_stages=2, enable_fp_fusion=False
            )
        )
        ops.append(
            _stage_packet[(width * 256 // pack,)](
                t,
                w,
                buf,
                y,
                start,
                width,
                pack,
                True,
                8192,
                num_warps=4,
                enable_fp_fusion=False,
            )
        )
        if not serial:
            transfer.wait_stream(stream)
        submit(pair, remote, buf, start * 10496, width * 10496, transfer)
        start += width
    if not serial:
        stream.wait_stream(transfer)
    pair.fence()
    ops.append(_staged_finish[(524288 // read,)](own, y, widths, read, num_warps=4))
    if info is not None:
        info.update(
            {
                j: dict(reg=k.n_regs, spill=k.n_spills, shared=k.metadata.shared)
                for j, k in enumerate(ops)
            }
        )
    return (y, t) if retain else y
