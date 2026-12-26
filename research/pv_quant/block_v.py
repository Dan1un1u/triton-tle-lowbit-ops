"""Causal channel calibration from the first 8K of the dynamic physical cache."""

import torch
import triton
import triton.language as tl


@triton.jit
def _stats(
    vc, vs, table, partial, NP: tl.constexpr, SV: tl.constexpr, SS: tl.constexpr
):
    # Skip two always-protected prefix pages. Pages are not assumed contiguous.
    i, h = tl.program_id(0), tl.program_id(1)
    page = tl.load(table + 2 + i)
    valid = (page >= 0) & (page < NP)
    page = tl.where(valid, page, 0).to(tl.int64)
    t = tl.arange(0, 128)
    d = tl.program_id(2) * 16 + tl.arange(0, 16)
    vi = tl.load(vc + page * SV + h * 16384 + d[:, None] * 128 + t[None, :], valid, 0)
    row = tl.load(vs + page * SS + t * 2 + h, valid, 0.0)
    v = vi.to(tl.float32) * row[None, :]
    offset = i * 256 + h * 128 + d
    tl.store(partial + offset, tl.max(tl.abs(v), axis=1))
    tl.store(partial + 62 * 256 + offset, tl.sum(v, axis=1))


@triton.jit
def _reduce(partial, meta):
    channel = tl.program_id(0) * 16 + tl.arange(0, 16)
    i = tl.arange(0, 64)
    idx = i[:, None] * 256 + channel[None, :]
    peak = tl.max(tl.load(partial + idx, i[:, None] < 62, 0.0), axis=0)
    total = tl.sum(tl.load(partial + 62 * 256 + idx, i[:, None] < 62, 0.0), axis=0)
    sv = tl.maximum(peak, 1e-5) * (1.0 / 127.0)
    center = tl.div_rn(total * (1.0 / 7936.0), sv)
    tl.store(meta + channel, sv)
    tl.store(meta + 256 + channel, center)


def fit(v, table):
    assert table.stride(-1) == 1 and table.shape[1] >= 64
    assert v.codes.stride()[1:] == (1, 16384, 128) and v.scales.stride()[1:] == (2, 1)
    partial = torch.empty((2, 62, 256), dtype=torch.float32, device=v.codes.device)
    meta = partial.new_empty((2, 2, 128))
    _stats[(62, 2, 8)](
        v.codes,
        v.scales,
        table,
        partial,
        v.codes.size(0),
        v.codes.stride(0),
        v.scales.stride(0),
        num_warps=4,
    )
    _reduce[(16,)](partial, meta, num_warps=2)
    return meta
