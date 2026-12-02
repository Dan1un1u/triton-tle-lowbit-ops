"""Measure the complete grouped projection with device-side tile metadata."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import csv
from collections import defaultdict
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl

import bench_gemm_profile as graph_bench
from bench_grouped_routes import K, N, NUM_EXPERTS, TOP_K, reference, relative_l2, route_case, weights
from bench_tle_n_reuse import pack
from probe_tle_grouped_gemm import worklist
from live_route_kernels import BK, BM, BN, grouped_live, make_schedule, merge_token_order


@triton.jit
def prepare_indirect(probs, order, logits, rows, M: tl.constexpr, TILE: tl.constexpr):
    output = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = output < M
    pos = tl.load(order + output, live, other=0)
    value = tl.load(probs + pos, live, other=0).to(tl.float32)
    tl.store(logits + output, value, live)
    tl.store(rows + output, (pos // 8).to(tl.int64), live)


@triton.jit
def prepare_gather(probs, order, logits, rows, M: tl.constexpr, TILE: tl.constexpr,
                   BANK: tl.constexpr, BANKS: tl.constexpr):
    output = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = output < M
    pos = tl.load(order + output, live, other=0).to(tl.int32)
    value = tl.full((TILE,), 0, tl.bfloat16)
    ix = tl.arange(0, BANK)
    for bank in tl.static_range(BANKS):
        start = bank * BANK
        source = tl.load(probs + start + ix, start + ix < M, other=0)
        local = pos - start
        selected = tl.gather(source, tl.maximum(0, tl.minimum(BANK - 1, local)), axis=0)
        value = tl.where((local >= 0) & (local < BANK), selected, value)
    tl.store(logits + output, value.to(tl.float32), live)
    tl.store(rows + output, (pos // 8).to(tl.int64), live)


def prepare_triton(probs, order, tile, bank=None):
    m = probs.numel()
    logits = torch.empty(m, dtype=torch.float32, device=probs.device)
    rows = torch.empty(m, dtype=torch.int64, device=probs.device)
    grid = (triton.cdiv(m, tile),)
    if bank is None:
        prepare_indirect[grid](probs, order, logits, rows, m, tile, num_warps=4, multibuffer=False)
    else:
        prepare_gather[grid](probs, order, logits, rows, m, tile, bank, triton.cdiv(m, bank),
                             num_warps=4, multibuffer=False)
    return logits, rows


def trace(path, graph, calls):
    api = torch_npu.profiler
    config = api._ExperimentalConfig(
        profiler_level=api.ProfilerLevel.Level2,
        aic_metrics=api.AiCMetrics.PipeUtilization,
        data_simplification=False,
    )
    repeats = 3
    with api.profile(
        activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
        schedule=api.schedule(wait=0, warmup=0, active=repeats, repeat=1),
        on_trace_ready=api.tensorboard_trace_handler(str(path)),
        experimental_config=config,
    ) as record:
        for _ in range(repeats):
            graph.replay()
            torch.npu.synchronize()
            record.step()
    source, = path.rglob("kernel_details.csv")
    phases = defaultdict(float)
    nodes = 0
    with source.open(newline="") as handle:
        for row in csv.DictReader(handle):
            phases[row["Name"]] += float(row["Duration(us)"])
            nodes += 1
    assert nodes and nodes % (calls * repeats) == 0
    return {"csv": str(source.relative_to(path.parent)), "sha256": sha256(source.read_bytes()).hexdigest(),
            "nodes": nodes, "samples": repeats, "phases_us_per_call": {
                name: value / (calls * repeats) for name, value in phases.items()
            }}


def dispatcher_replay(tokens, expert_ids, expert_counts, logical_order, rng):
    hidden = torch.randn((tokens, 2048), generator=rng).bfloat16().npu()
    ids = expert_ids.int().contiguous().npu()

    def dispatch(mode):
        return torch_npu.npu_moe_init_routing_v2(
            hidden, ids, active_num=ids.numel(), expert_num=NUM_EXPERTS, expert_tokens_num_type=1,
            expert_tokens_num_flag=True, active_expert_range=[0, NUM_EXPERTS], quant_mode=1,
            row_idx_type=mode,
        )

    baseline = dispatch(0)
    exp = dispatch(1)
    assert torch.equal(baseline[1].cpu().flatten().int(), logical_order)
    assert torch.equal(exp[1].cpu().flatten().long(), logical_order.argsort())
    assert torch.equal(baseline[2].cpu().long(), expert_counts)
    assert torch.equal(exp[2].cpu().long(), expert_counts)
    assert baseline[0].dtype == exp[0].dtype == torch.int8
    for pos in (0, 2, 3):
        assert torch.equal(baseline[pos], exp[pos])
    graph_bench.CALLS_PER_GRAPH = 8
    graphs = {f"row_idx_type_{mode}": graph_bench.capture(lambda mode=mode: dispatch(mode)) for mode in (0, 1)}
    timings = graph_bench.interleaved(graphs)
    return exp[1].flatten(), {"median_us": {key: median(value) for key, value in timings.items()},
                              "samples_us": timings,
                              "same_codes_scales_counts": True, "quant_mode": 1,
                              "hidden_shape": list(hidden.shape)}


def write(out, data):
    path = out.with_suffix(".tmp")
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    path.replace(out)


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(20261130)
    wi, sw, wf = weights(args)
    npu_weight = torch_npu.npu_format_cast(wi.transpose(1, 2).contiguous().npu(), 29)
    bf16_weight = torch_npu.npu_format_cast(wf.transpose(1, 2).contiguous().npu(), 29)
    assert torch_npu.get_npu_format(npu_weight) == torch_npu.get_npu_format(bf16_weight) == 29
    torch.npu.config.allow_internal_format = False
    npu_scale = sw.contiguous().npu()
    fp32_scale = npu_scale.float()
    tiled_weight = pack(wi, BN, BK).npu()

    route_case(1024, generator)
    torch.randn((1024 * TOP_K, K), generator=generator)
    torch.rand((1024 * TOP_K, 1), generator=generator)
    tokens = 8192
    routes_cpu, order_cpu, order, counts, expert_ids = route_case(tokens, generator)
    routes_cpu = routes_cpu.bfloat16()
    host_x = torch.randn((tokens * TOP_K, K), generator=generator)
    host_x *= torch.rand((tokens * TOP_K, 1), generator=generator) * 1.8 + 0.2
    host_x[0].zero_()
    host_x = host_x.bfloat16()
    x, routes, groups = host_x.npu(), routes_cpu.npu(), counts.npu()
    assignments, dispatch = dispatcher_replay(tokens, expert_ids, counts, order_cpu, generator)
    assignments = assignments.to(torch.int32)
    assert torch.equal(assignments.cpu().long(), order_cpu.argsort())
    graph_bench.CALLS_PER_GRAPH = 1
    planned, result = graph_bench.capture(lambda: make_schedule(groups, x.shape[0]))

    def check_schedule(host_counts):
        # The captured plan must honor updated counts and empty experts.
        groups.copy_(host_counts.to(groups.dtype))
        planned.replay()
        torch.npu.synchronize()
        baseline = worklist(host_counts, BM)
        *vectors, length = result
        ntiles = len(baseline[0])
        assert length.item() == ntiles
        assert all(torch.equal(a[:ntiles], b) for a, b in zip(vectors, baseline))
        return ntiles

    expected_tiles = check_schedule(counts)
    concentrated = torch.zeros_like(counts)
    concentrated[0] = 127
    concentrated[-1] = x.shape[0] - 127
    extreme_tiles = check_schedule(concentrated)
    assert check_schedule(counts) == expected_tiles
    print("FLAGOS_LIVE_ROUTE_REFERENCE", flush=True)
    expected, _ = reference(host_x, routes_cpu.float(), order_cpu, counts, wi, sw)

    def prepare(tile, bank):
        return prepare_triton(routes, assignments, tile, bank)

    def gemm(bf16):
        if bf16:
            return torch_npu.npu_grouped_matmul(
                x=[x], weight=[bf16_weight], group_list=groups, group_list_type=1, group_type=0, split_item=2,
            )[0]
        a, s = torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_grouped_matmul(
            x=[a], weight=[npu_weight], group_list=groups, group_list_type=1, group_type=0, split_item=2,
            scale=[npu_scale], per_token_scale=[s], output_dtype=torch.bfloat16,
        )[0]

    def merge(output):
        return torch_npu.npu_moe_token_unpermute(permuted_tokens=output, sorted_indices=order, probs=routes)

    def fused(a, s, metadata):
        logits, rows = metadata
        return torch_npu.npu_grouped_matmul_finalize_routing(
            a, npu_weight, groups, scale=fp32_scale, pertoken_scale=s,
            logit=logits, row_index=rows, output_bs=tokens, group_list_type=1,
        ).bfloat16()

    def fused_full(tile, bank):
        a, s = torch_npu.npu_dynamic_quant(x)
        return fused(a, s, prepare(tile, bank))

    def tle_projection(assign_direct):
        a, s = torch_npu.npu_dynamic_quant(x)
        plan = make_schedule(groups, x.shape[0])
        out = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=x.device)
        grouped_live[(24,)](
            a, tiled_weight, s, npu_scale, *plan, assignments, out, K, N, BM, BN, BK, assign_direct,
            num_warps=4, multibuffer=False, enable_fp_fusion=False,
        )
        if not assign_direct:
            return merge(out)
        result = torch.empty((tokens, N), dtype=torch.bfloat16, device=x.device)
        merge_token_order[(tokens // 8, N // 256)](out, routes, result, N, TOP_K, 8, 256,
                                                 num_warps=4, multibuffer=False, enable_fp_fusion=False)
        return result

    fast_meta = prepare(1024, 16384)
    assert torch.equal(fast_meta[0].cpu(), routes_cpu.flatten()[order_cpu.argsort()].float())
    assert torch.equal(fast_meta[1].cpu(), order_cpu.argsort() // TOP_K)
    calls = {
        "cann_bf16": lambda: merge(gemm(True)),
        "cann_w8a8": lambda: merge(gemm(False)),
        "fused_full_inline_gather": lambda: fused_full(1024, 16384),
        "tle_full_cann_merge": lambda: tle_projection(False),
        "tle_full_token_order_merge": lambda: tle_projection(True),
    }
    graph_bench.CALLS_PER_GRAPH = 4
    graphs, failures = {}, {}
    for label, fun in calls.items():
        print("FLAGOS_LIVE_ROUTE_CAPTURE", label, flush=True)
        try:
            graphs[label] = graph_bench.capture(fun)
        except Exception as issue:
            if not label.startswith("tle"):
                raise
            failures[label] = {"type": type(issue).__name__, "lines": str(issue).splitlines()[-18:]}
    normal, alternate, originals = {}, {}, {}
    repeat_same_input = {}
    for label, (graph, output) in graphs.items():
        graph.replay()
        torch.npu.synchronize()
        if label != "cann_bf16":
            normal[label] = relative_l2(output, expected)
            assert normal[label] < 0.01, (label, normal[label])
            originals[label] = output.clone()
            graph.replay()
            torch.npu.synchronize()
            repeat_same_input[label] = relative_l2(output, originals[label].cpu().float())
    routes.mul_(0.5)
    x.mul_(4.0)
    for label, (graph, output) in graphs.items():
        if label != "cann_bf16":
            graph.replay()
            torch.npu.synchronize()
            alternate[label] = relative_l2(output, expected * 2.0)
            assert alternate[label] < 0.01, (label, alternate[label])
    routes.mul_(2.0)
    x.mul_(0.25)
    restored = {}
    for label, original in originals.items():
        graph, output = graphs[label]
        graph.replay()
        torch.npu.synchronize()
        error = relative_l2(output, expected)
        assert error < 0.01, (label, error)
        restored[label] = {"reference_relative_l2": error, "bitwise": torch.equal(output, original),
                           "relative_l2_vs_first": relative_l2(output, original.cpu().float())}
    torch.npu.synchronize()
    samples = graph_bench.interleaved(graphs)
    medians = {label: median(times) for label, times in samples.items()}
    report = {
        "device": torch.npu.get_device_name(0), "cann": "9.0.0", "tokens": tokens, "top_k": TOP_K,
        "m": x.shape[0], "n": N, "k": K, "tp_local": 2, "expert_counts": counts.tolist(),
        "weight_format": "FRACTAL_NZ for BF16 and INT8", "route_prob_dtype": "BF16",
        "median_us": medians, "samples_us": samples, "relative_l2": normal,
        "same_graph_changed_x_and_weights_relative_l2": alternate,
        "ratios_vs_cann_bf16": {arm: medians["cann_bf16"] / medians[arm] for arm in normal},
        "under_83_percent_full": {arm: medians[arm] <= medians["cann_bf16"] * 0.83 for arm in normal},
        "same_input_replay_l2_vs_first": repeat_same_input,
        "same_graph_restored": restored,
        "scheduling_tiles": {"nominal": expected_tiles, "two_active_experts": extreme_tiles},
        "dispatch": dispatch, "failures": failures, "profiles": {}, "timing_completed": True,
    }
    write(args.output, report)
    print("FLAGOS_LIVE_ROUTE_TIMING", medians, normal, flush=True)
    for arm, (graph, _) in graphs.items():
        try:
            report["profiles"][arm] = trace(args.output.parent / arm, graph, graph_bench.CALLS_PER_GRAPH)
        except (RuntimeError, ValueError, AssertionError) as error:
            report["profiles"][arm] = {"error": str(error).splitlines()[-10:]}
        write(args.output, report)
    report["completed"] = True
    write(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8-checkpoint", type=Path, required=True)
    parser.add_argument("--float-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
