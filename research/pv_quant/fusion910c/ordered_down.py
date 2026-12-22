"""910C-only experimental change to routing-store and reduction. Private overlay."""

from hashlib import sha256
from pathlib import Path

import torch
from triton.compiler import CompiledKernel

import dma_runtime as native
from meta_clear_kernels import initialize
from route_tiles import rebase, reduce_routes, EXPONENTS
from route_math import base_exponent
from route_pins import FAST

N = 32768
D = 2048
BLOCK = 2048
BINDINGS = {}
PLANES = {"tree": 8, "pair": 4, "scaled": 1, "stock": 1}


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


def adjust_inputs(rows, order, ids, ws):
    if not FAST:
        return rebase(rows, order, ids, ws)
    import route_fast

    addr = ws.data_ptr()
    if addr not in EXPONENTS:
        EXPONENTS[addr] = (ws, base_exponent(float(ws.float().abs().max())))
    aligned = route_fast.align(FAST["arrange"], rows, order, ids)
    gain, inv = route_fast.bounds(aligned, EXPONENTS[addr][1])
    return route_fast.adjust(FAST["apply"], rows, ids, gain), inv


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
        rows, inv = adjust_inputs(rows, order, ids, ws)
    if profile is not None:
        profile[2].record()
    native.launch(
        {"half": BINDINGS[kind]}, "half", x, packed, rows, ws, plan, mapping, buf
    )
    if profile is not None:
        profile[3].record()
    if kind == "stock":
        return buf.bfloat16()
    if kind == "scaled" and FAST and FAST["restore"] != "tle":
        import route_fast

        return route_fast.restore(int(FAST["restore"]), buf.view(torch.int32), inv)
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
