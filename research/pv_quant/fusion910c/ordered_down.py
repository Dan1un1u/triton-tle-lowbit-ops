"""910C-only experimental change to routing-store and reduction. Private overlay."""

from hashlib import sha256
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.compiler import CompiledKernel

import dma_runtime as native
from meta_clear_kernels import initialize
from route_math import base_exponent, MAX_SHIFT

N = 32768
D = 2048
BLOCK = 2048
BINDINGS = {}
PLANES = {"tree": 8, "pair": 4, "scaled": 1, "stock": 1}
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


def link(root, kind, x, packed, folded, ws, plan, ids, output):
    bm, bn = native.LAYOUTS["half"]
    assert tuple(x.shape) == (N * 8, 384) and tuple(output.shape) == (N, D)
    args = (x, packed, folded, ws, *plan, ids, output, 384, D, bm, bn, native.BK, False)
    source = native.grouped_live.warmup(*args, grid=native.GRID, **native.CONFIG)
    assert sha256(source.asm["npubin"]).hexdigest() == native.FACTORY["half"]
    meta = {k: v for k, v in source.metadata_group.items() if k.endswith(".json")}
    assert len(meta) == 1
    payload = (Path(__file__).parent / ("route-" + kind + ".o")).read_bytes()
    import route_pins

    expected = route_pins.BINARIES[kind]
    assert sha256(payload).hexdigest() == expected
    root.mkdir(exist_ok=True)
    file = root / f"route-{kind}.npubin"
    file.write_bytes(payload)
    inst = CompiledKernel(source.src, {**meta, file.name: str(file)}, expected)
    assert inst.asm["npubin"] == payload
    BINDINGS[kind] = inst


def project(kind, x, packed, rows, ws, plan, ids, order, buf, profile=None):
    assert kind in BINDINGS and buf.shape == (PLANES[kind] * N, D)
    if kind in ("tree", "pair"):
        mapping = order
    else:
        mapping = ids
    assert (
        mapping.numel() == N * 8
        and mapping.is_contiguous()
        and mapping.dtype == torch.int32
    )
    if profile is not None:
        profile[1].record()
    inv = rows
    if kind == "scaled":
        rows, inv = rebase(rows, order, ids, ws)
    if profile is not None:
        profile[2].record()
    native.launch(
        {"half": BINDINGS[kind]}, "half", x, packed, rows, ws, plan, mapping, buf
    )
    if profile is not None:
        profile[3].record()
    if kind == "stock":
        return buf.bfloat16()
    out = torch.empty((N, D), device=x.device, dtype=torch.bfloat16)
    src = buf.view(torch.int32) if kind == "scaled" else buf
    reduce_routes[(N * D // BLOCK,)](
        src, out, inv, PLANES[kind], N * D, BLOCK, num_warps=4, multibuffer=False
    )
    return out


def run(kind, x, packed, scales, ws, counts, prob, order, bm, clear, profile=None):
    assert (
        order.dtype == torch.int32 and order.is_contiguous() and order.numel() == N * 8
    )
    result = torch.empty((PLANES[kind] * N, D), dtype=torch.float32, device=x.device)
    # For a pure scatter there is no initial zero to add. Every row gets one writer.
    dest = (
        result
        if kind != "tree"
        else torch.empty((32,), dtype=torch.float32, device=x.device)
    )
    rows, ids, plan = initialize(
        counts, prob, order, scales, bm, dest, clear, scale_rebase=128.0
    )
    return project(kind, x, packed, rows, ws, plan, ids, order, result, profile)
