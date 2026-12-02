"""Compare separate and fused preparation for the same TLE grouped projection."""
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
from metadata_kernels import prepare_with_plan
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
    print("FLAGOS_GEMM_META_CLEAR_REFERENCE", flush=True)
    _, reference = references(host_x, routes_cpu, order_cpu, counts, codes, channel_scales)
    a, row_scale = torch_npu.npu_dynamic_quant(x)
    folded, ids = prepare(routes, assignments, row_scale)
    plan = schedule(groups, x.shape[0], args.arm)
    accumulator = torch.zeros((tokens, N), dtype=torch.float32, device=x.device)
    kernels = {args.arm: link_atomic(args.output.parent / "linked", a, tiled, folded, scales, plan,
                                    ids, accumulator, arm=args.arm)}

    def verify_meta(host_counts):
        groups.copy_(host_counts)
        folded_joint, ids_joint, plan_joint = prepare_with_plan(groups, routes, assignments, row_scale, bm)
        existing = schedule(groups, x.shape[0], args.arm)
        assert torch.equal(folded, folded_joint) and torch.equal(ids, ids_joint)
        count = existing[-1].item()
        assert count == plan_joint[-1].item()
        for separate, combined in zip(existing[:-1], plan_joint[:-1]):
            assert torch.equal(separate[:count], combined[:count])
        return count

    print("FLAGOS_GEMM_META_CLEAR_VALIDATE", flush=True)
    concentrated = torch.zeros_like(counts)
    concentrated[0] = 127
    concentrated[-1] = x.shape[0] - 127
    plan_checks = {"nominal": verify_meta(counts), "two_active_experts": verify_meta(concentrated),
                   "restored": verify_meta(counts)}
    verified = []
    failures = {}
    for clear_tile in (8192, 16384):
        print("FLAGOS_GEMM_META_CLEAR_VALIDATE_TILE", clear_tile, flush=True)
        guard = torch.full((tokens, N), 19.0, dtype=torch.float32, device=x.device)
        try:
            actual, actual_ids, actual_plan = initialize(groups, routes, assignments, row_scale, bm, guard, clear_tile)
            assert torch.equal(actual, folded) and torch.equal(actual_ids, ids)
            count = plan[-1].item()
            assert count == actual_plan[-1].item()
            for separate, combined in zip(plan[:-1], actual_plan[:-1]):
                assert torch.equal(separate[:count], combined[:count])
            assert not torch.count_nonzero(guard).item()
        except (RuntimeError, AssertionError) as error:
            failures[str(clear_tile)] = {"type": type(error).__name__, "detail": str(error).splitlines()[-16:]}
            print("FLAGOS_GEMM_META_CLEAR_FAILED", clear_tile, failures[str(clear_tile)], flush=True)
        else:
            verified.append(clear_tile)
    assert verified, failures
    del a, row_scale, folded, ids, plan, accumulator, guard

    def fp16():
        output = torch_npu.npu_grouped_matmul(
            x=[x_fp16], weight=[weights_fp16], group_list=groups, group_list_type=1, group_type=0, split_item=2,
        )[0]
        assert output.dtype == torch.float16
        return torch_npu.npu_moe_token_unpermute(permuted_tokens=output, sorted_indices=order, probs=routes_fp16)

    def candidate(clear_tile=None):
        a, row_scale = torch_npu.npu_dynamic_quant(x)
        if clear_tile is None:
            folded, ids, plan = prepare_with_plan(groups, routes, assignments, row_scale, bm)
            accumulator = torch.zeros((tokens, N), dtype=torch.float32, device=x.device)
        else:
            accumulator = torch.empty((tokens, N), dtype=torch.float32, device=x.device)
            folded, ids, plan = initialize(groups, routes, assignments, row_scale, bm, accumulator, clear_tile)
        launch(kernels, args.arm, a, tiled, folded, scales, plan, ids, accumulator)
        return accumulator.bfloat16()

    arms = {"cann_fp16": fp16, "tle_separate_clear": candidate}
    for tile in verified:
        arms[f"tle_clear_{tile}"] = lambda tile=tile: candidate(tile)
    graph_bench.CALLS_PER_GRAPH = 4
    graph_bench.ROUNDS = 48
    print("FLAGOS_GEMM_META_CLEAR_CAPTURE", flush=True)
    graphs = {name: graph_bench.capture(arm) for name, arm in arms.items()}
    errors = {}
    for name in (label for label in arms if label.startswith("tle_")):
        graph, output = graphs[name]
        graph.replay()
        torch.npu.synchronize()
        assert output.dtype == torch.bfloat16 and output.shape == reference.shape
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
        errors[name] = {"original": original_error, "updated": updated_error, "restored": restored_error}
        assert max(errors[name].values()) < 0.01
    samples = graph_bench.interleaved(graphs)
    medians = {key: median(values) for key, values in samples.items()}
    report = {
        "device": torch.npu.get_device_name(0), "m": x.shape[0], "n": N, "k": K, "tile": [bm, bn, BK],
        "epilogue_binary_sha256": BINARIES[args.arm], "selection_report_sha256": args.selection_sha256,
        "source_smoke_sha256": args.smoke_sha256, "rounds": graph_bench.ROUNDS,
        "calls_per_replay": graph_bench.CALLS_PER_GRAPH, "plan_checks_exact": plan_checks,
        "median_us": medians, "samples_us": samples, "relative_l2_to_independent_pytorch": errors,
        "prepared_zero_verified_tiles": verified, "failures": failures,
        "ratios_to_fp16": {name: medians[name] / medians["cann_fp16"] for name in errors},
        "metadata_pair_sha256": args.metadata_pair_sha256, "profiles": {},
    }
    write(args.output, report)
    print("FLAGOS_GEMM_META_CLEAR_TIMING", medians, errors, flush=True)
    for name, (graph, _) in graphs.items():
        report["profiles"][name] = trace(args.output.parent / name, graph, graph_bench.CALLS_PER_GRAPH)
        write(args.output, report)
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
    parser.add_argument("--metadata-pair-sha256", required=True)
    run(parser.parse_args())
