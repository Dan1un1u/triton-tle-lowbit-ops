"""Probe a Triton-TLE translation of grouped INT8 GEMM and routed reduction."""
import argparse
from itertools import accumulate
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

import bench_gemm_profile as graph_bench
from bench_grouped_routes import K, N, TOP_K, reference, relative_l2, route_case, weights


@triton.jit
def grouped_projection(codes, weights, row_scale, channel_scale, starts, stops, experts,
                       logits, indices, dst, TILES: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       FUSED: tl.constexpr):
    column_tiles: tl.constexpr = N // BN
    for job in range(tl.program_id(0), TILES * column_tiles, tl.num_programs(0)):
        tile = job // column_tiles
        start = tl.load(starts + tile)
        stop = tl.load(stops + tile)
        expert = tl.load(experts + tile)
        rows = start + tl.arange(0, BM)
        cols = job % column_tiles * BN + tl.arange(0, BN)
        depth = tl.arange(0, BK)
        active = rows < stop
        accumulator = tl.zeros((BM, BN), tl.int32)
        for step in range(K // BK):
            reduction = step * BK + depth
            a = tle.load(codes + rows[:, None] * K + reduction[None, :],
                         active[:, None], other=0, is_async=True)
            w = tle.load(weights + (expert * N + cols[None, :]) * K + reduction[:, None],
                         is_async=True)
            accumulator = tl.dot(a, w, accumulator, out_dtype=tl.int32)
        row = tl.load(row_scale + rows, active, other=0)
        channel = tl.load(channel_scale + expert * N + cols).to(tl.float32)
        value = accumulator.to(tl.float32) * row[:, None] * channel[None, :]
        if FUSED:
            token = tl.load(indices + rows, active, other=0)
            logit = tl.load(logits + rows, active, other=0)
            pos = token[:, None] * N + cols[None, :]
            tl.atomic_add(dst + pos, value * logit[:, None], mask=active[:, None], sem="relaxed")
        else:
            pos = rows[:, None] * N + cols[None, :]
            tl.store(dst + pos, value, active[:, None])


def worklist(counts, block):
    queue = []
    ends = tuple(accumulate(counts.tolist()))
    for expert, (begin, end) in enumerate(zip((0, *ends), ends)):
        for row in range(begin, end, block):
            queue.append((row, end, expert))
    return tuple(torch.tensor(field, dtype=torch.int32).npu() for field in zip(*queue))


def measure(path, name, tokens, rng, host, device):
    wi, sw, _ = host
    weights_nd, weights_nz, scale = device
    probs_cpu, order_cpu, order, counts, _ = route_case(tokens, rng)
    probs_cpu = probs_cpu.bfloat16()
    probs = probs_cpu.npu()
    assignment = order_cpu.argsort()
    indices = (assignment // TOP_K).int().contiguous().npu()
    selected_probs = probs_cpu.flatten()[assignment].float().contiguous().npu()
    groups = counts.npu()
    x_host = torch.randn((tokens * TOP_K, K), generator=rng).bfloat16()
    x_host[0].zero_()
    x = x_host.npu()
    a, s = torch_npu.npu_dynamic_quant(x)
    expected, _ = reference(x_host, probs_cpu.float(), order_cpu, counts, wi, sw)
    block_m, block_n, block_k = 32, 64, 64
    schedule = worklist(counts, block_m)
    tiles = schedule[0].numel()
    scale_fp32 = scale.float()
    indices_int64 = indices.long()

    def native_grouped():
        return torch_npu.npu_grouped_matmul(
            x=[a], weight=[weights_nz], scale=[scale], per_token_scale=[s],
            group_list=groups, group_list_type=1, group_type=0, split_item=2,
            output_dtype=torch.bfloat16,
        )[0]

    def merge(output):
        return torch_npu.npu_moe_token_unpermute(
            permuted_tokens=output, sorted_indices=order, probs=probs,
        )

    def vendor_fused():
        return torch_npu.npu_grouped_matmul_finalize_routing(
            a, weights_nz, groups, scale=scale_fp32, pertoken_scale=s, logit=selected_probs,
            row_index=indices_int64, output_bs=tokens, group_list_type=1,
        ).bfloat16()

    def tle_project(fused, core_count):
        if fused:
            out = torch.zeros((tokens, N), dtype=torch.float32, device=x.device)
        else:
            out = torch.empty((a.shape[0], N), dtype=torch.bfloat16, device=x.device)
        grouped_projection[(core_count,)](
            a, weights_nd, s, scale, *schedule, selected_probs, indices, out, tiles,
            K, N, block_m, block_n, block_k, fused,
            num_warps=4, multibuffer=False, enable_fp_fusion=False,
        )
        return out.bfloat16() if fused else merge(out)

    calls = {"cann_grouped_merge": lambda: merge(native_grouped()), "cann_fused": vendor_fused}
    calls["tle_grouped_24"] = lambda: tle_project(False, 24)
    calls["tle_fused_24"] = lambda: tle_project(True, 24)
    if tokens <= 16:
        calls["tle_grouped_1"] = lambda: tle_project(False, 1)
        calls["tle_fused_1"] = lambda: tle_project(True, 1)
    graphs, results = {}, {}
    graph_bench.CALLS_PER_GRAPH = 4 if tokens > 16 else 8
    for arm, call in calls.items():
        print("FLAGOS_TLE_GROUP_PROBE", name, arm, flush=True)
        try:
            result = {"eager_l2": [relative_l2(call(), expected) for _ in range(3)]}
            results[arm] = result
            if max(result["eager_l2"]) >= 0.01:
                continue
            graph, output = graph_bench.capture(call)
            replay_errors = []
            for _ in range(3):
                graph.replay()
                torch.npu.synchronize()
                replay_errors.append(relative_l2(output, expected))
            result["replay_l2"] = replay_errors
            if max(replay_errors) < 0.01:
                s.mul_(2.0)
                try:
                    graph.replay()
                    torch.npu.synchronize()
                    result["changed_row_scale_l2"] = relative_l2(output, expected * 2.0)
                finally:
                    s.mul_(0.5)
                if result["changed_row_scale_l2"] < 0.01:
                    graphs[arm] = graph, output
        except Exception as error:
            results.setdefault(arm, {})["error"] = {
                "type": type(error).__name__,
                "message": str(error).splitlines()[-22:],
            }
    assert {"cann_grouped_merge", "cann_fused"}.issubset(graphs)
    samples = graph_bench.interleaved(graphs)
    medians = {arm: median(values) for arm, values in samples.items()}
    print("FLAGOS_TLE_GROUP_RESULT", name, medians, flush=True)
    info = {
        "case": name, "tokens": tokens, "m": x_host.size(0), "k": K, "n": N,
        "program_tile": [block_m, block_n, block_k], "gmm_row_tiles": tiles,
        "results": results, "median_us": medians, "samples_us": samples,
        "profiles": {},
    }
    for arm, (graph, _) in graphs.items():
        if arm.endswith("_1"):
            continue
        try:
            info["profiles"][arm] = graph_bench.profile(path / f"{name}-{arm}", graph)
        except (RuntimeError, AssertionError, ValueError) as error:
            info["profiles"][arm] = {"error": str(error).splitlines()[-8:]}
    return info


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(20261202)
    host = weights(args)
    integer, scale, _ = host
    device = (
        integer.contiguous().npu(),
        torch_npu.npu_format_cast(integer.transpose(1, 2).contiguous().npu(), 29),
        scale.npu(),
    )
    torch.npu.config.allow_internal_format = False
    report = {"device": torch.npu.get_device_name(0), "cann": "9.0.0",
              "boundary": "INT8 input and route metadata ready through combined BF16 output",
              "precomputed": ["expert worklist", "CANN NZ weight packing", "group-ordered route metadata"],
              "timed": ["GEMM", "scale application", "routed combine", "atomic output clear and cast"],
              "cases": []}
    for name, tokens in (("irregular_16", 16), ("prefill_1024", 1024)):
        report["cases"].append(measure(args.output.parent, name, tokens, generator, host, device))
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8-checkpoint", type=Path, required=True)
    parser.add_argument("--float-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
