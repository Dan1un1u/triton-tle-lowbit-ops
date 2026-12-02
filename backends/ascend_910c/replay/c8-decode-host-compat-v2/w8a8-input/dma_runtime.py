"""Bind the FP32 FlagTree schedule to a 910C DMA accumulation epilogue."""
from hashlib import sha256
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.compiler import CompiledKernel

from e2e_bench_common import CHUNK
from live_route_kernels import BK, BM, BN, grouped_live, make_schedule, tile_schedule

LAYOUTS = {"direct": (BM, BN), "wide": (64, 512)}
FACTORY = {
    "direct": "7d68cce70bdeee574c52e9bf7d96c56cbd8c2771fb0964df250ebf95f92d38d6",
    "wide": "e50fd3953888c92568777cd8931229c4654dfb1cbfcb2847f8639dfe5a5f6f73",
}
BINARIES = {
    "direct": "de6d9f670c9762279cdf92422b8af333ec9514b58d6e9c311f4f85e46f63e6eb",
    "wide": "736df9a938ef21a11edf02f049718b2d37048feb608074d91fdb69466ae9c11b",
}
if CHUNK == 16384:
    BINARIES["direct"] = "8f3deb2c7f515fed024a50a4e41f21aa468ee9c866893f4643e22ceb9a8b789d"
if CHUNK == 32768:
    BINARIES["direct"] = "a85a16b3a9738358051ffae5422286e384aaf5d404fd1baf03ab8486d09e3220"
for name,pin in (("bundle","b6e05875b6a66aaecb0e3cd52a7688c1f9e538b9a0dd24af5a6d35f163b44e84"),("resident","af52af2b3639a3b344b70faa0a78071b7a4c383c03a9af5fe29be09c2c9a4777")):
    LAYOUTS[name] = LAYOUTS["direct"]
    FACTORY[name] = FACTORY["direct"]
    BINARIES[name] = pin
LAYOUTS["half"] = LAYOUTS["resident"]
FACTORY["half"] = FACTORY["resident"]
BINARIES["half"] = "b127adb4195bac02e7f48a2a8d750cb430c6bf3b21d80a3bfe6dc0ae5a610d1b"
GRID = (24, 1, 1)
CONFIG = dict(num_warps=4, multibuffer=False, enable_fp_fusion=False)


def schedule(counts, rows, arm):
    bm = LAYOUTS[arm][0]
    if bm == BM:
        return make_schedule(counts, rows)
    experts = counts.numel()
    capacity = triton.cdiv(rows, bm) + experts - 1
    starts = torch.empty(capacity, dtype=torch.int32, device=counts.device)
    stops = torch.empty_like(starts)
    owners = torch.empty_like(starts)
    total = torch.empty((), dtype=torch.int32, device=counts.device)
    tile_schedule[(triton.cdiv(capacity, 32),)](
        counts, starts, stops, owners, total, experts, capacity, 32, bm,
        num_warps=4, multibuffer=False,
    )
    return starts, stops, owners, total


def link_atomic(workspace, a, weight, scale_row, scale_col, plan, ids, output, *, arm):
    assert output.dtype == torch.float32 and output.shape[1] == 2048 and output.is_contiguous()
    assert ids.dtype == torch.int32 and ids.numel() >= triton.cdiv(a.shape[0], 8) * 8
    bm, bn = LAYOUTS[arm]
    args = (a, weight, scale_row, scale_col, *plan, ids, output, 384, 2048, bm, bn, BK, False)
    source = grouped_live.warmup(*args, grid=GRID, **CONFIG)
    assert sha256(source.asm["npubin"]).hexdigest() == FACTORY[arm]
    workspace.mkdir(exist_ok=True)
    metadata = {key: filename for key, filename in source.metadata_group.items() if key.endswith(".json")}
    assert len(metadata) == 1
    root = {8192: "/compiled", 16384: "/compiled-16k", 32768: "/compiled-32k"}[CHUNK]
    assert CHUNK == 32768 and arm in ("direct","bundle","resident","half")
    assert a.shape == (CHUNK * 8, 384) and output.shape == (CHUNK, 2048)
    binary = Path("/compiled-column/column-32.o") if arm == "direct" else Path("/compiled-resident",f"{arm}.o")
    if arm == "half":
        binary = Path("/compiled-half/half.o")
    raw = binary.read_bytes()
    expected = BINARIES[arm]
    assert sha256(raw).hexdigest() == expected
    path = workspace / f"{arm}.npubin"
    path.write_bytes(raw)
    kernel = CompiledKernel(source.src, {**metadata, path.name: str(path)}, expected)
    assert kernel.asm["npubin"] == raw
    return kernel


def launch(kernels, arm, lhs, weight, scale_row, scale_col, plan, ids, output):
    bm, bn = LAYOUTS[arm]
    kernels[arm][GRID](lhs, weight, scale_row, scale_col, *plan, ids, output, 384, 2048, bm, bn, BK, False)


@triton.jit
def routed_scale(probs, order, original, folded, ids, M: tl.constexpr, TILE: tl.constexpr,
                 BANK: tl.constexpr, BANKS: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = row < M
    assignment = tl.load(order + row, live, other=0).to(tl.int32)
    value = tl.full((TILE,), 0, tl.bfloat16)
    lane = tl.arange(0, BANK)
    for bank in tl.static_range(BANKS):
        first = bank * BANK
        source = tl.load(probs + first + lane, first + lane < M, other=0)
        offset = assignment - first
        selected = tl.gather(source, tl.minimum(tl.maximum(offset, 0), BANK - 1), axis=0)
        value = tl.where((offset >= 0) & (offset < BANK), selected, value)
    scale = tl.load(original + row, live, other=0.0)
    tl.store(folded + row, scale * value.to(tl.float32), live)
    tl.store(ids + row, assignment // 8, live)


def prepare(probs, order, scales):
    rows = probs.numel()
    assert rows == order.numel() == scales.numel() and probs.shape[1] == 8
    folded = torch.empty_like(scales)
    ids = torch.empty(triton.cdiv(rows, 8) * 8, dtype=torch.int32, device=probs.device)
    routed_scale[(triton.cdiv(rows, 1024),)](
        probs, order, scales, folded, ids, rows, 1024, 16384, triton.cdiv(rows, 16384),
        num_warps=4, multibuffer=False,
    )
    return folded, ids
