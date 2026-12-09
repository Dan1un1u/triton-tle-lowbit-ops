"""Check paired Gate/Up MMAC scheduling for Qwen3 BW1000 Prefill."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.runtime.errors import HSACOError

from lowbit_ops.backends.hygon_bw1000.prefill_moe import (
    _encode_product, _expert_tile_coordinates, _tile_experts, fused_gate_swiglu,
)
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.gemm.kernels import expert_row_tiles


@triton.jit
def _paired_gate_up(
    X, W, XS, WS, Order, Ends, TileEnds, Owner, Out, ROWS: tl.constexpr,
    TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP: tl.constexpr, PACKED: tl.constexpr,
):
    tile, column = _expert_tile_coordinates(TILES, 768 // BN, GROUP)
    expert = tl.load(Owner + tile)
    if expert < 128:
        start = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        tile_start = tl.load(TileEnds + expert - 1, expert > 0, 0)
        row = start + (tile - tile_start) * BM + tl.arange(0, BM)
        source = tl.load(Order + row, row < ROWS, 0).to(tl.int32) // 8
        pairs = tl.arange(0, 2 * BN)
        if PACKED:
            physical_col = column * (2 * BN) + pairs
        else:
            physical_col = column * BN + (pairs % BN) + (pairs // BN) * 768
        depth = tl.arange(0, BK)
        xptr = X + source[:, None] * 2048 + depth[None, :]
        wptr = W + (expert * 1536 + physical_col[:, None]) * 2048 + depth[None, :]
        acc = tl.zeros((BM, 2 * BN), tl.int32)
        for k in range(0, 2048, BK):
            a = tl.load(xptr + k, row[:, None] < ROWS, 0)
            b = tl.load(wptr + k)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
        scale_x = tl.load(XS + source, row < stop, 0)
        scale_w = tl.load(WS + expert * 1536 + physical_col)
        rounded = (acc.to(tl.float32) * scale_x[:, None] * scale_w[None, :]).to(tl.bfloat16).to(tl.float32)
        gate, up = tl.split(tl.trans(tl.reshape(rounded, (BM, 2, BN)), (0, 2, 1)))
        result = gate * up * (1.0 / (1.0 + tl.exp(-gate)))
        col = column * BN + tl.arange(0, BN)
        tl.store(Out + row[:, None] * 768 + col[None, :], result, row[:, None] < stop)


def pack_weights(matrix, scale, tile_n):
    # Keep each pair of Gate/Up column tiles next to one another.
    weights = matrix.view(128, 2, 768 // tile_n, tile_n, 2048).transpose(1, 2)
    scales = scale.view(128, 2, 768 // tile_n, tile_n).transpose(1, 2)
    return weights.contiguous().view_as(matrix), scales.contiguous().view_as(scale)


def run_candidate(x, w, xs, ws, order, counts, bm, bn, bk, warps, stages, group, packed):
    rows = order.numel()
    ends, tile_ends = expert_row_tiles(counts, block_m=bm)
    tiles = min(rows, triton.cdiv(rows, bm) + 127)
    owner = torch.empty(tiles, device=x.device, dtype=torch.int32)
    _tile_experts[(triton.cdiv(tiles, 16),)](tile_ends, owner, tiles, 128, num_warps=4)
    mid = torch.empty((rows, 768), device=x.device, dtype=torch.bfloat16)
    code = torch.empty_like(mid, dtype=torch.int8)
    scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    _paired_gate_up[(tiles * (768 // bn),)](
        x, w, xs, ws, order, ends, tile_ends, owner, mid,
        rows, tiles, bm, bn, bk, group, packed,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
    )
    _encode_product[(triton.cdiv(rows, 16),)](
        mid, code, scale, rows, 16, num_warps=4, enable_fp_fusion=False,
    )
    return code, scale


def reference(x, w, xs, ws, order, experts, positions):
    source = order[positions].to(torch.int64) // 8
    expert = experts[positions].to(torch.int64)
    pieces = []
    for token, expert_id in zip(source.split(8), expert.split(8), strict=True):
        values = x[token][:, None, :].to(torch.int32)
        weights = w[expert_id].to(torch.int32)
        projected = ((values * weights).sum(dim=-1, dtype=torch.int32).float()
                     * xs[token, None] * ws[expert_id])
        gate, up = projected.bfloat16().float().chunk(2, dim=-1)
        product = (gate * up * torch.reciprocal(1 + torch.exp(-gate))).bfloat16().float()
        scales = product.abs().amax(-1) / 127.0
        codes = (product / torch.where(scales > 0, scales, 1)[:, None]).round().clamp(-127, 127)
        pieces.append(codes * scales[:, None])
    return torch.cat(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    gen = torch.Generator(device=DEVICE).manual_seed(27421)
    tokens, experts = 8192, 128
    logits = torch.randn((tokens, experts), device=DEVICE, generator=gen)
    logits[:, :4].add_(1.75)
    route = logits.topk(8, dim=-1).indices.flatten()
    ordered_experts, order = route.sort()
    counts = torch.bincount(route, minlength=experts).to(torch.int32)
    x = torch.randint(-127, 128, (tokens, 2048), device=DEVICE, dtype=torch.int8, generator=gen)
    x[0].zero_()
    w = torch.randint(-127, 128, (128, 1536, 2048), device=DEVICE, dtype=torch.int8, generator=gen)
    xs = torch.rand(tokens, device=DEVICE, generator=gen) * .004 + .003
    ws = torch.rand((128, 1536), device=DEVICE, generator=gen) * .003 + .002
    selected = torch.cat((torch.linspace(0, route.numel() - 1, 256, device=DEVICE).to(torch.int64),
                          (order < 8).nonzero().flatten()))
    expected = reference(x, w, xs, ws, order, ordered_experts, selected)

    def control():
        return fused_gate_swiglu(
            x, w, xs, ws, counts, tile_m=64, tile_n=128, tile_k=64,
            route_order=order, warps=4, stages=1,
        )

    configs = [
        (64, 64, 64, 4, 1, 1, False), (64, 64, 64, 4, 1, 1, True),
        (64, 128, 64, 4, 1, 1, False), (64, 128, 64, 4, 1, 1, True),
        (64, 64, 128, 4, 2, 1, True), (64, 128, 128, 8, 2, 1, True),
        (128, 64, 128, 8, 2, 1, True), (64, 64, 128, 4, 2, 4, True),
        (32, 128, 128, 4, 2, 4, True),
    ]
    result = {}
    for bm, bn, bk, warps, stages, group, packed in configs:
        label = f"m{bm}-n{bn}-k{bk}-wave{warps}-stage{stages}-group{group}-packed{int(packed)}"
        weights, scales = pack_weights(w, ws, bn) if packed else (w, ws)
        try:
            timing, outputs = paired(
                {"control": control, "candidate": lambda: run_candidate(
                    x, weights, xs, scales, order, counts, bm, bn, bk, warps, stages, group, packed
                )}, burst=3, rounds=5,
            )
            a, b = outputs["control"], outputs["candidate"]
            timing["bitwise_codes"] = torch.equal(a[0], b[0])
            timing["bitwise_scales"] = torch.equal(a[1], b[1])
            if not (timing["bitwise_codes"] and timing["bitwise_scales"]):
                timing["full_l2_current"] = validate(label, b[0].float() * b[1][:, None],
                                                     a[0].float() * a[1][:, None])
            timing["sampled_pytorch_l2"] = validate(label, b[0][selected].float() * b[1][selected, None], expected)
            result[label] = timing
        except (RuntimeError, ValueError, triton.CompilationError, HSACOError) as error:
            result[label] = {"error": str(error)}
        print("GATE_PAIR", label, json.dumps({k: v for k, v in result[label].items() if k != "samples_us"}), flush=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
