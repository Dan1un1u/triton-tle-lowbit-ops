"""Repeat the complete CANN FP16 versus TLE replay with the same fixture."""
import argparse
from pathlib import Path
from statistics import median

import torch
import torch_npu

import bench_gemm_profile as graph_bench
from bench_grouped_routes import K, N, TOP_K, relative_l2, route_case, weights
from bench_tle_live_route import dispatcher_replay, references, trace, write
from bench_tle_n_reuse import pack
from dma_runtime import BINARIES, LAYOUTS, launch, link_atomic, prepare, schedule
from live_route_kernels import BK
from meta_clear_kernels import initialize


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(20261130)
    codes, channel_scales, float_weights = weights(args)
    bm, bn = LAYOUTS[args.arm]
    tiled = pack(codes, bn, BK).npu()
    scales = channel_scales.contiguous().npu()
    torch.npu.config.allow_internal_format = True
    weights_fp16 = torch_npu.npu_format_cast(float_weights.transpose(1, 2).contiguous().npu().half(), 29)
    assert torch_npu.get_npu_format(weights_fp16) == 29
    torch.npu.config.allow_internal_format = False

    # Keep the random stream identical to the completed seven-arm run.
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
    x_fp16, routes_fp16 = x.half(), routes.half()
    assignments, _ = dispatcher_replay(tokens, expert_ids, counts, order_cpu, generator)
    assignments = assignments.to(torch.int32)
    assert torch.equal(assignments.cpu().long(), order_cpu.argsort())
    print("FLAGOS_GEMM_PAIR_REFERENCE", flush=True)
    _, reference = references(host_x, routes_cpu, order_cpu, counts, codes, channel_scales)
    a, row_scale = torch_npu.npu_dynamic_quant(x)
    folded, ids = prepare(routes, assignments, row_scale)
    plan = schedule(groups, x.shape[0], args.arm)
    accumulator = torch.zeros((tokens, N), dtype=torch.float32, device=x.device)
    kernels = {args.arm: link_atomic(args.output.parent / "linked", a, tiled, folded, scales, plan,
                                    ids, accumulator, arm=args.arm)}
    del a, row_scale, folded, ids, plan, accumulator

    def fp16():
        output = torch_npu.npu_grouped_matmul(
            x=[x_fp16], weight=[weights_fp16], group_list=groups, group_list_type=1, group_type=0, split_item=2,
        )[0]
        assert output.dtype == torch.float16
        return torch_npu.npu_moe_token_unpermute(permuted_tokens=output, sorted_indices=order, probs=routes_fp16)

    def candidate():
        a, row_scale = torch_npu.npu_dynamic_quant(x)
        accumulator = torch.empty((tokens, N), dtype=torch.float32, device=x.device)
        folded, ids, plan = initialize(groups, routes, assignments, row_scale, bm, accumulator, args.clear_tile)
        launch(kernels, args.arm, a, tiled, folded, scales, plan, ids, accumulator)
        return accumulator.bfloat16()

    arms = {"cann_fp16": fp16, "tle_atomic": candidate}
    graph_bench.CALLS_PER_GRAPH = 4
    graph_bench.ROUNDS = 48
    trials = []
    report = {
        "arm": args.arm, "device": torch.npu.get_device_name(0), "tokens": tokens, "top_k": TOP_K,
        "m": x.shape[0], "n": N, "k": K, "tile": [bm, bn, BK],
        "epilogue_binary_sha256": BINARIES[args.arm],
        "selection_report_sha256": args.selection_sha256,
        "source_smoke_sha256": args.smoke_sha256,
        "clear_report_sha256": args.metadata_sha256, "clear_tile": args.clear_tile,
        "rounds_per_trial": graph_bench.ROUNDS, "calls_per_replay": graph_bench.CALLS_PER_GRAPH,
        "threshold_candidate_over_fp16": 0.83, "threshold_correctness_relative_l2": 0.01,
        "trials": trials, "profiles": {},
    }

    for trial_number, labels in enumerate((tuple(arms), tuple(reversed(arms))), start=1):
        graphs = {name: graph_bench.capture(arms[name]) for name in labels}
        graph, output = graphs["tle_atomic"]
        graph.replay()
        torch.npu.synchronize()
        assert output.dtype == torch.bfloat16 and output.shape == reference.shape
        first = output.clone()
        original_error = relative_l2(output, reference)
        x.mul_(4.0)
        routes.mul_(0.5)
        graph.replay()
        torch.npu.synchronize()
        updated_error = relative_l2(output, (reference * 2.0).bfloat16().float())
        x.mul_(0.25)
        routes.mul_(2.0)
        graph.replay()
        torch.npu.synchronize()
        restored_error = relative_l2(output, reference)
        restored_replay_vs_first = relative_l2(output, first.cpu().float())
        assert max(original_error, updated_error, restored_error) < 0.01
        samples = graph_bench.interleaved(graphs)
        medians = {key: median(values) for key, values in samples.items()}
        ratio = medians["tle_atomic"] / medians["cann_fp16"]
        trials.append({
            "capture_order": labels, "samples_us": samples, "median_us": medians,
            "candidate_over_fp16": ratio, "passes_fp16_gate": ratio <= 0.83,
            "distance_to_gate_us": medians["tle_atomic"] - 0.83 * medians["cann_fp16"],
            "relative_l2_to_independent_pytorch": {
                "original": original_error, "updated": updated_error, "restored": restored_error,
            },
            "restored_replay_relative_l2_vs_first": restored_replay_vs_first,
        })
        write(args.output, report)
        print("FLAGOS_GEMM_PAIR_TIMING", labels, medians, ratio, flush=True)
        for name, (profile_graph, _) in graphs.items():
            key = f"capture_{trial_number}_{name}"
            report["profiles"][key] = trace(args.output.parent / key, profile_graph, graph_bench.CALLS_PER_GRAPH)
            write(args.output, report)
        del graphs, graph, profile_graph, output, first
    report["passes_both_pairs"] = all(trial["passes_fp16_gate"] for trial in trials)
    report["completed"] = True
    write(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8-checkpoint", type=Path, required=True)
    parser.add_argument("--float-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(LAYOUTS), required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--smoke-sha256", required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--clear-tile", type=int, choices=(8192, 16384), required=True)
    run(parser.parse_args())
