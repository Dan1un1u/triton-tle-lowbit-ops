"""Choose the partner bit inside a 256-column gate fragment.

Repack once per weight. Deinterleave registers after INT32 dequant + BF16
rounding, before SiLU. No quantization or output-layout change is allowed.
"""

import torch
import triton
import triton.language as tl
import mlp_kernels as mk


def pack(w, sw, cut):
    assert cut in (1, 2, 4, 8, 16, 32, 64, 128)

    def p(x):
        return (
            x.view(128, 2, 384 // cut, cut, -1).transpose(1, 2).contiguous().view_as(x)
        )

    return p(w), p(sw)


@triton.jit
def _separate(value, BM: tl.constexpr, CUT: tl.constexpr):
    if CUT == 1:
        a, b = tl.split(tl.reshape(value, (BM, 128, 2)))
        return a, b
    else:
        tmp = tl.reshape(value, (BM * (128 // CUT), 2, CUT))
        a, b = tl.split(tl.permute(tmp, (0, 2, 1)))
        return tl.reshape(a, (BM, 128)), tl.reshape(b, (BM, 128))


@triton.jit
def _slab(
    X,
    W,
    XS,
    WS,
    Out,
    low,
    end,
    expert,
    col,
    M: tl.constexpr,
    CUT: tl.constexpr,
    CAST: tl.constexpr,
):
    first = tl.minimum(low, 65536 - M)
    val = mk._dot_pair(X, W, XS, WS, expert * 3 + col, first, low, end, M, 64, True)
    if CAST:
        g, u = _separate(val.to(tl.float32), M, CUT)
    else:
        rg, ru = _separate(val, M, CUT)
        g, u = rg.to(tl.float32), ru.to(tl.float32)
    z = tl.where(g == 0.78515625, 0.5392377376556396, g * tl.sigmoid(g))
    y = (z * u).to(tl.bfloat16)
    rows = first + tl.arange(0, M)
    keep = (rows >= low) & (rows < end)
    tl.store(
        Out + rows[:, None] * 384 + (col * 128 + tl.arange(0, 128))[None, :],
        y,
        keep[:, None],
    )


@triton.jit
def _bit_gate(
    X, W, XS, WS, Out, Ends, Tiles, Owners, CUT: tl.constexpr, CAST: tl.constexpr
):
    pid = tl.program_id(0)
    tile = pid // 3
    col = pid % 3
    e = tl.load(Owners + tile)
    if e < 128:
        left = tl.load(Ends + e - 1, e > 0, 0)
        end = tl.load(Ends + e)
        off = tl.load(Tiles + e - 1, e > 0, 0)
        low = left + (tile - off) * 256
        if end - low <= 128:
            _slab(X, W, XS, WS, Out, low, end, e, col, 128, CUT, CAST)
        else:
            _slab(X, W, XS, WS, Out, low, end, e, col, 256, CUT, CAST)


def apply(c, weights, plan, cut, cast, warps=8, stages=2, res=None):
    x = c.ec
    temp = torch.empty((65536, 384), device=x.device, dtype=torch.bfloat16)
    q = torch.empty((65536, 384), device=x.device, dtype=torch.int8)
    s = torch.empty(65536, device=x.device, dtype=torch.float32)
    launch = _bit_gate[(383 * 3,)](
        x,
        weights[0],
        c.es,
        weights[1],
        temp,
        *plan,
        cut,
        cast,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    mk._finish_packed[(32768,)](temp, q, s, 2, num_warps=2, enable_fp_fusion=False)
    if res is not None:
        res.update(
            regs=launch.n_regs,
            spills=launch.n_spills,
            shared=launch.metadata.shared,
            int8_mma="matrix.mad.i32" in launch.asm.get("llir", ""),
        )
    return q, s
