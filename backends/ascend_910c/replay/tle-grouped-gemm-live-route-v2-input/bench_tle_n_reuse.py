"""Compare wider N tiles and buffering on the frozen 8K grouped GEMM."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import torch
import torch_npu
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

import bench_gemm_profile as bench
from bench_grouped import reference
from bench_grouped_routes import K, N, NUM_EXPERTS, TOP_K, relative_l2, route_case, weights
from probe_tle_grouped_gemm import worklist


@triton.jit
def tiled_grouped_gemm(codes, weights, row_scales, channels, starts, stops, experts, output,
                       TILES: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       K: tl.constexpr, N: tl.constexpr, PACKED: tl.constexpr):
    column_tiles: tl.constexpr = N // BN
    k_tiles: tl.constexpr = K // BK
    for job in range(tl.program_id(0), TILES * column_tiles, tl.num_programs(0)):
        tile = job // column_tiles
        column_block = job % column_tiles
        expert = tl.load(experts + tile)
        start = tl.load(starts + tile)
        end = tl.load(stops + tile)
        row = start + tl.arange(0, BM)
        column_in_block = tl.arange(0, BN)
        column = column_block * BN + column_in_block
        k_in_block = tl.arange(0, BK)
        live = row < end
        accum = tl.zeros((BM, BN), tl.int32)
        for step in range(k_tiles):
            k = step * BK + k_in_block
            left = tle.load(codes + row[:, None] * K + k[None, :],
                            live[:, None], other=0, is_async=True)
            if PACKED:
                base = ((expert * column_tiles + column_block) * k_tiles + step) * BN * BK
                offset = base + column_in_block[None, :] * BK + k_in_block[:, None]
            else:
                offset = (expert * N + column[None, :]) * K + k[:, None]
            right = tle.load(weights + offset, is_async=True)
            accum = tl.dot(left, right, accum, out_dtype=tl.int32)
        row_scale = tl.load(row_scales + row, live, other=0)
        channel_scale = tl.load(channels + expert * N + column).to(tl.float32)
        result = accum.to(tl.float32) * row_scale[:, None] * channel_scale[None, :]
        tl.store(output + row[:, None] * N + column[None, :], result, live[:, None])


def pack(weight, bn, bk):
    return weight.reshape(NUM_EXPERTS, N // bn, bn, K // bk, bk).transpose(2, 3).contiguous()


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(20261202)
    wi, sw, wf = weights(args)
    nw = torch_npu.npu_format_cast(wi.transpose(1, 2).contiguous().npu(), 29)
    nf = torch_npu.npu_format_cast(wf.transpose(1, 2).contiguous().npu(), 29)
    assert torch_npu.get_npu_format(nw) == torch_npu.get_npu_format(nf) == 29
    torch.npu.config.allow_internal_format = False
    packed_weights = {bn: pack(wi, bn, 128).npu() for bn in (128, 256)}
    channel = sw.npu()
    route_case(16, rng)
    torch.randn((16 * TOP_K, K), generator=rng)
    tokens = 8192
    _, _, _, counts, _ = route_case(tokens, rng)
    x = torch.randn((tokens * TOP_K, K), generator=rng).bfloat16().npu()
    x[0].zero_()
    a, scales = torch_npu.npu_dynamic_quant(x)
    groups = counts.npu()
    expected = reference(a, scales, wi, sw, counts.tolist())
    options = {
        "tle_m256_n128": (256, 128, False),
        "tle_m128_n256": (128, 256, False),
        "tle_m256_n128_buffered": (256, 128, True),
        "tle_m128_n256_buffered": (128, 256, True),
    }
    plans = {bm: worklist(counts, bm) for bm in (128, 256)}

    def native(original):
        arguments = {"x": [x], "weight": [nf]} if original else {
            "x": [a], "weight": [nw], "scale": [channel],
            "per_token_scale": [scales], "output_dtype": torch.bfloat16,
        }
        return torch_npu.npu_grouped_matmul(
            group_list=groups, group_list_type=1, group_type=0, split_item=2, **arguments,
        )[0]

    def candidate(bm, bn, buffered):
        out = torch.empty((a.shape[0], N), dtype=torch.bfloat16, device=x.device)
        plan = plans[bm]
        tiled_grouped_gemm[(24,)](
            a, packed_weights[bn], scales, channel, *plan, out,
            plan[0].numel(), bm, bn, 128, K, N, True,
            num_warps=4, multibuffer=buffered, enable_fp_fusion=False,
        )
        return out

    calls = {"cann_bf16": lambda: native(True), "cann_w8a8": lambda: native(False)}
    calls.update({name: lambda params=params: candidate(*params) for name, params in options.items()})
    graphs, checks, failures = {}, {}, {}
    bench.CALLS_PER_GRAPH = 4
    for name, compute in calls.items():
        print("FLAGOS_TLE_TILE_CAPTURE", name, flush=True)
        try:
            graph, output = bench.capture(compute)
            graph.replay()
            torch.npu.synchronize()
            if name != "cann_bf16":
                error = relative_l2(output, expected)
                assert error < 0.01
                checks[name] = error
            graphs[name] = graph, output
        except Exception as error:
            failures[name] = {"type": type(error).__name__, "detail": str(error).splitlines()[-16:]}
    assert {"cann_bf16", "cann_w8a8", "tle_m256_n128"} <= set(graphs)
    originals = {name: output.clone() for name, (_, output) in graphs.items() if name != "cann_bf16"}
    original_scale = scales.clone()
    scales[1::3].mul_(1.25)
    revised_reference = reference(a, scales, wi, sw, counts.tolist())
    revised_errors = {}
    for name, original in originals.items():
        graph, output = graphs[name]
        graph.replay()
        torch.npu.synchronize()
        assert not torch.equal(output, original), name
        revised_errors[name] = relative_l2(output, revised_reference)
        assert revised_errors[name] < 0.01, (name, revised_errors[name])
    scales.copy_(original_scale)
    for name, original in originals.items():
        graph, output = graphs[name]
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(output, original), name

    samples = bench.interleaved(graphs)
    medians = {arm: median(times) for arm, times in samples.items()}
    report = {
        "device": torch.npu.get_device_name(0), "cann": "9.0.0", "shape": [tokens * TOP_K, K, N],
        "active_experts": int(counts.count_nonzero()), "groups": counts.tolist(),
        "options": options, "rows_per_expert_tiles": {bm: plan[0].numel() for bm, plan in plans.items()},
        "boundary": "GEMM input ready to expert BF16 output, with weight packing and scheduling precomputed",
        "constants": {"K_tile": 128, "cores": 24, "work_per_graph": bench.CALLS_PER_GRAPH},
        "l2_after_row_scale_change": revised_errors,
        "graph_restored_bitwise": True,
        "samples_us": samples, "median_us": medians, "l2_vs_pytorch": checks,
        "failures": failures, "profiles": {},
    }
    print("FLAGOS_TLE_TILE_RESULT", medians, failures.keys(), flush=True)
    write(args.output, report)
    for name, (graph, _) in graphs.items():
        try:
            prof = bench.profile(args.output.parent / name, graph)
            with (args.output.parent / prof["csv"]).open(newline="") as stream:
                kernel_rows = list(csv.DictReader(stream))
            counters = {}
            for column in kernel_rows[0]:
                if column.startswith(("aic_", "aiv_")) and column.endswith("_time(us)"):
                    samples = [float(row[column]) for row in kernel_rows if row[column] not in ("", "N/A", "-", "NA")]
                    if samples and any(samples):
                        counters[column] = mean(samples)
            prof["device_counter_mean_us"] = counters
            report["profiles"][name] = prof
        except (RuntimeError, ValueError, AssertionError) as error:
            report["profiles"][name] = {"error": str(error)}
        write(args.output, report)
    report["completed"] = True
    write(args.output, report)


def write(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8-checkpoint", type=Path, required=True)
    parser.add_argument("--float-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
