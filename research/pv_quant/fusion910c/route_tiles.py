"""910C metadata and output tiles shared by the probe and private model worker."""

import torch
import triton
import triton.language as tl
from route_math import base_exponent, MAX_SHIFT

N = 32768
EXPONENTS = {}


@triton.jit
def shifts(per_token, multiplier, inv, q, BLOCK: tl.constexpr, CAP: tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    grid = tl.program_id(0) * (BLOCK * 8) + tl.arange(0, BLOCK * 8)
    m = tl.max(tl.abs(tl.load(per_token + grid).reshape((BLOCK, 8))), axis=1)
    exponent = m.to(tl.int32, bitcast=True) >> 23
    gain = tl.minimum(q + 127 - exponent, CAP)
    tl.store(multiplier + ix, ((127 + gain) << 23).to(tl.float32, bitcast=True))
    tl.store(inv + ix, ((127 - gain) << 23).to(tl.float32, bitcast=True))


def rebase(rows, order, ids, ws):
    addr = ws.data_ptr()
    if addr not in EXPONENTS:
        # Weight buffers are resident and immutable across requests. Keep a
        # reference so this address cannot be recycled for a different tensor.
        EXPONENTS[addr] = (ws, base_exponent(float(ws.float().abs().max())))
    q = EXPONENTS[addr][1]
    sorted_rows = torch.empty_like(rows)
    sorted_rows.scatter_(0, order.long(), rows)
    gain = torch.empty((N,), dtype=torch.float32, device=rows.device)
    inv = torch.empty_like(gain)
    shifts[(N // 128,)](
        sorted_rows, gain, inv, q, 128, MAX_SHIFT, num_warps=4, multibuffer=False
    )
    return rows * gain.index_select(0, ids), inv


@triton.jit
def reduce_routes(
    raw, output, inv, PLANES: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr
):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if PLANES == 1:
        total = tl.load(raw + ix).to(tl.float32) * tl.load(inv + tl.program_id(0))
    else:
        a = tl.load(raw + ix)
        b = tl.load(raw + ix + SIZE)
        c = tl.load(raw + ix + 2 * SIZE)
        d = tl.load(raw + ix + 3 * SIZE)
        group = (a + b) + (c + d)
        if PLANES == 4:
            total = group
        else:
            e = tl.load(raw + ix + 4 * SIZE)
            f = tl.load(raw + ix + 5 * SIZE)
            g = tl.load(raw + ix + 6 * SIZE)
            h = tl.load(raw + ix + 7 * SIZE)
            total = group + ((e + f) + (g + h))
    tl.store(output + ix, total.to(tl.bfloat16))
