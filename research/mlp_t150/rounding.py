"""Quantify the effect of the SiLU exponential and reciprocal at a BF16 boundary."""

import torch
import triton
import triton.language as tl
from triton.language.extra.corex import libdevice

from portable.swiglu import _swiglu_codes


@triton.jit
def _silu(x, MODE: tl.constexpr):
    if MODE == 0 or MODE == 2:
        a = tl.exp(-x)
    else:
        a = libdevice.exp(-x)
    if MODE == 2 or MODE == 3:
        f = libdevice.rcp_rn(1.0 + a)
    else:
        f = 1.0 / (1.0 + a)
    return x * f


@triton.jit
def _unary(X, Y, MODE: tl.constexpr):
    offset = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(X + offset).to(tl.float32)
    tl.store(Y + offset, _silu(x, MODE))


def unary(x, mode):
    assert x.numel() % 256 == 0
    out = torch.empty_like(x, dtype=torch.float32)
    _unary[(x.numel() // 256,)](x, out, mode, num_warps=1, enable_fp_fusion=False)
    return out


@triton.jit
def _decode_act(X, Y, S, LUT, MODE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    g = tl.load(X + r * 768 + c, c < 384, 0.0)
    u = tl.load(X + r * 768 + 384 + c, c < 384, 0.0).to(tl.float32)
    if MODE == 4:
        silu = tl.load(LUT + g.to(tl.uint16, bitcast=True).to(tl.int32))
    else:
        silu = _silu(g.to(tl.float32), MODE)
    z = (silu * u).to(tl.bfloat16).to(tl.float32)
    s = tl.max(tl.abs(z), 0) * (1.0 / 127.0)
    tl.store(S + r, s)
    tl.store(Y + r * 384 + c, _swiglu_codes(z, s), c < 384)


def apply(x, mode, warps=4, lut=None):
    assert x.dtype == torch.bfloat16 and x.shape[1] == 768 and x.is_contiguous()
    y = torch.empty((len(x), 384), device=x.device, dtype=torch.int8)
    s = torch.empty(len(x), device=x.device, dtype=torch.float32)
    _decode_act[(len(x),)](
        x, y, s, lut, mode, 512, num_warps=warps, enable_fp_fusion=False
    )
    return y, s


def domain(device):
    return (
        (torch.arange(65536, dtype=torch.int32, device=device) << 16)
        .view(torch.float32)
        .bfloat16()
    )


def make_table(device):
    x = domain(device).float()
    return x * torch.reciprocal(1.0 + torch.exp(-x))


def install(mode):
    from qwen3_int8 import t150_moe as tm

    original = tm.swiglu_int8
    if mode not in ("exact", "table"):
        raise ValueError(mode)
    table = None

    def routed(x):
        nonlocal table
        if x.shape != (8, 768):
            return original(x)
        if mode == "table" and table is None:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("initialize coefficient table before capture")
            table = make_table(x.device)
        return apply(x, 4 if mode == "table" else 1, 4, table)

    tm.swiglu_int8 = routed
