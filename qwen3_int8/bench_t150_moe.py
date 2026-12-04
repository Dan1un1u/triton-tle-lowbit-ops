"""Validate Qwen3 expert routing and compare W8A8 products in GPU graphs."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from ixformer.inference import functions as ixf

from portable.swiglu import swiglu_int8
from quant_attention.benchmark import time_pair
from quant_attention.reference import relative_l2
from qwen3_int8.bench_gemm import latency_samples
from qwen3_int8.int8_gemm import expert_row_tiles, grouped_int8_gemm
from qwen3_int8.t150_moe import (
    PREFILL_DOWN_BLOCK_SHAPE,
    PREFILL_GATE_BLOCK_SHAPE,
    PREFILL_GATE_STAGES,
    PREFILL_GATE_WARPS,
    blocked_expert_gemm,
    expand_expert_input,
    expert_products,
    route_gemv,
)
from qwen3_int8.validate_t150_portable import check


def graph_run(invoke, repeats):
    invoke()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = invoke()
    elapsed = latency_samples(graph.replay, torch.cuda, 2, repeats)
    return output, graph, {"median_us": median(elapsed), "samples_us": elapsed}


def torch_rows(activation, weight, activation_scale, weight_scale, input_rows, experts):
    inputs = activation[input_rows].cpu().int()
    input_scales = activation_scale[input_rows].cpu().float().reshape(-1)
    expected = []
    for i, expert in enumerate(experts.cpu().tolist()):
        product = inputs[i:i + 1] @ weight[expert].cpu().int().T
        scale = weight_scale[expert].cpu().float().reshape(-1)
        expected.append((product.float() * input_scales[i] * scale).bfloat16())
    return torch.cat(expected)


def compare_dot_epilogue(x, w, xs, ws, routes, bounds, counts, *, block_shape, dtype, repeats,
                         num_stages=1, num_warps=4):
    resources = {"full": {}, "checksum": {}}

    def run(checksum):
        return blocked_expert_gemm(x, w, xs, ws, bounds, output_dtype=dtype,
                                   block_shape=block_shape, num_stages=num_stages, num_warps=num_warps,
                                   output_routes=routes,
                                   resources=resources["checksum" if checksum else "full"], dot_checksum=checksum)

    full, full_graph, _ = graph_run(lambda: run(False), repeats)
    sums, dot_graph, _ = graph_run(lambda: run(True), repeats)
    counts = counts.cpu().tolist()
    expert = next(i for i, count in enumerate(counts) if count)
    block_m, block_n, _ = block_shape
    sample = x[:min(block_m, counts[expert])].cpu().int() @ w[expert, :block_n].cpu().int().T
    torch.testing.assert_close(sums[0].cpu(), sample.sum().to(torch.int32), rtol=0, atol=0)
    paired = time_pair(torch.cuda, full_graph.replay, dot_graph.replay, 4, repeats)
    return {
        "full_us": paired["fp16"] * 1000,
        "checksum_us": paired["low_bit"] * 1000,
        "resources": resources,
        "checked_tile": True,
        "output_shape": list(full.shape),
    }


def check_workload(rows, repeats, rng, *, probe_tiles):
    experts, top_k, width, intermediate = 128, 8, 2048, 384
    ids = ((torch.randint(experts, (rows, 1), generator=rng) + 17 * torch.arange(top_k)) % experts)
    ids = ids.to(device="cuda", dtype=torch.int32)
    codes = torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8)
    scales = torch.rand((rows,), device="cuda") * 0.005 + 0.001
    gate_weight = torch.randint(-127, 128, (experts, intermediate * 2, width), device="cuda", dtype=torch.int8)
    down_weight = torch.randint(-127, 128, (experts, width, intermediate), device="cuda", dtype=torch.int8)
    gate_scale = torch.rand((experts, intermediate * 2), device="cuda") * 0.01 + 0.001
    down_scale = torch.rand((experts, width), device="cuda") * 0.01 + 0.001
    layer = SimpleNamespace(global_num_experts=experts, w13_weight=gate_weight, w2_weight=down_weight,
                            w13_weight_scale=gate_scale, w2_weight_scale=down_scale)
    dtype = torch.bfloat16
    src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index(ids, experts)
    routes = dst_src.reshape(-1).contiguous()
    inverse = src_dst.reshape(-1).long()
    token = routes.long() // top_k
    tile = (16, 128, 128) if rows == 1 else (128, 128, 128)
    offsets = expert_row_tiles(sizes, block_m=tile[0])
    gate_offsets = expert_row_tiles(sizes, block_m=PREFILL_GATE_BLOCK_SHAPE[0]) if rows > 1 else offsets
    flat_ids = ids.reshape(-1)
    points = torch.arange(top_k, device="cuda") if rows == 1 else torch.linspace(
        0, rows * top_k - 1, 24, device="cpu",
    ).long().cuda()
    sampled_ids = flat_ids[points]
    expected_gate = torch_rows(codes, gate_weight, scales, gate_scale, points // top_k, sampled_ids)

    def shared_gate():
        return grouped_int8_gemm(codes.index_select(0, token), gate_weight, scales.index_select(0, token),
                                 gate_scale, offsets, output_dtype=dtype, block_shape=tile, num_stages=1)

    def special_gate():
        if rows == 1:
            return route_gemv(codes, gate_weight, scales, gate_scale, ids, output_dtype=dtype, broadcast_input=True)
        expert_codes, expert_scales = expand_expert_input(codes, scales, routes, top_k)
        return blocked_expert_gemm(expert_codes, gate_weight, expert_scales, gate_scale, gate_offsets,
                                   output_dtype=dtype, block_shape=PREFILL_GATE_BLOCK_SHAPE,
                                   num_stages=PREFILL_GATE_STAGES, num_warps=PREFILL_GATE_WARPS,
                                   read_full_tiles=True, direct_tile_lookup=True)

    gate, _, report = graph_run(shared_gate, repeats)
    report["relative_l2"] = check(gate[inverse[points]], expected_gate)
    results = {"shared_gate": report}
    special, _, report = graph_run(special_gate, repeats)
    special_rows = points if rows == 1 else inverse[points]
    report["relative_l2"] = check(special[special_rows], expected_gate)
    results["special_gate"] = report

    hidden, hidden_scale = swiglu_int8(gate)
    expected_down = torch_rows(hidden, down_weight, hidden_scale, down_scale, inverse[points], sampled_ids)

    def shared_down():
        expanded = grouped_int8_gemm(hidden, down_weight, hidden_scale, down_scale, offsets,
                                     output_dtype=dtype, block_shape=tile, num_stages=1)
        return expanded.index_select(0, inverse)

    if rows == 1:
        route_hidden = hidden.index_select(0, inverse)
        route_scales = hidden_scale.index_select(0, inverse)

    def special_down():
        if rows == 1:
            return route_gemv(route_hidden, down_weight, route_scales, down_scale, ids,
                              output_dtype=dtype, broadcast_input=False)
        return blocked_expert_gemm(hidden, down_weight, hidden_scale, down_scale, offsets, output_dtype=dtype,
                                   block_shape=PREFILL_DOWN_BLOCK_SHAPE, num_stages=1, output_routes=routes,
                                   read_full_tiles=True)

    product = ixf.moe_w8a8_group_gemv if rows == 1 else ixf.moe_w8a8_group_gemm
    native_sizes = sizes if rows == 1 else sizes.cpu()
    native_layout = 0 if rows == 1 else "NN"
    native_gate_weight = gate_weight.transpose(-1, -2).contiguous()
    native_down_weight = down_weight.transpose(-1, -2).contiguous()
    expanded, expanded_scales = codes.index_select(0, token), scales.index_select(0, token)

    def native_gate():
        return product(input=expanded, weight=native_gate_weight, i_scales=expanded_scales, w_scales=gate_scale,
                       output_dtype=dtype, tokens_per_experts=native_sizes, format=native_layout)

    def native_down():
        return product(input=hidden, weight=native_down_weight, i_scales=hidden_scale, w_scales=down_scale,
                       output_dtype=dtype, tokens_per_experts=native_sizes, dst_to_src=dst_src, format=native_layout)

    for name, invoke in (("shared_down", shared_down), ("special_down", special_down),
                         ("native_gate", native_gate), ("native_down", native_down)):
        output, _, report = graph_run(invoke, repeats)
        if name == "shared_down":
            shared_down_output = output
        if name == "native_gate":
            report["relative_l2"] = check(output[inverse[points]], expected_gate)
        else:
            report["relative_l2"] = check(output[points], expected_down)
        results[name] = report

    def pipeline():
        out = expert_products(layer, codes, scales, ids, ixf.moe_compute_token_index, output_dtype=dtype)
        if out is None:
            raise RuntimeError("the fixed Qwen3 test shape did not dispatch to the TianGai kernels")
        return out

    def shared_pipeline():
        original, sorted_routes, counts, _ = ixf.moe_compute_token_index(ids, experts)
        ordered_tokens = sorted_routes.reshape(-1).long() // top_k
        bounds = expert_row_tiles(counts, block_m=tile[0])
        sorted_activation = codes.index_select(0, ordered_tokens)
        sorted_scales = scales.index_select(0, ordered_tokens)
        intermediate = grouped_int8_gemm(sorted_activation, gate_weight, sorted_scales, gate_scale, bounds,
                                         output_dtype=dtype, block_shape=tile, num_stages=1)
        quantized, quant_scales = swiglu_int8(intermediate)
        projected = grouped_int8_gemm(quantized, down_weight, quant_scales, down_scale, bounds,
                                      output_dtype=dtype, block_shape=tile, num_stages=1)
        return projected.index_select(0, original.reshape(-1).long())

    def pipeline_reference(expert_ids):
        expected = torch_rows(codes, gate_weight, scales, gate_scale, points // top_k, expert_ids)
        reference_gate, reference_up = expected.float().chunk(2, dim=-1)
        dense = (torch.nn.functional.silu(reference_gate) * reference_up).bfloat16().float()
        row_scale = dense.abs().amax(-1) / 127
        ratio = dense / torch.where(row_scale[:, None] > 0, row_scale[:, None], 1)
        dependencies = ratio.round().clamp(-127, 127).to(torch.int8).cuda(), row_scale.cuda()
        return torch_rows(dependencies[0], down_weight, dependencies[1], down_scale,
                          torch.arange(points.numel(), device="cuda"), expert_ids)

    output, graph, report = graph_run(pipeline, repeats)
    expected = pipeline_reference(sampled_ids)
    report["relative_l2"] = check(output[points], expected)
    shared_output, shared_graph, shared_report = graph_run(shared_pipeline, repeats)
    shared_report["relative_l2"] = check(shared_output[points], expected)
    rounds = time_pair(torch.cuda, shared_graph.replay, graph.replay, 4, repeats)
    shared_report["paired_median_us"] = 1000 * rounds["fp16"]
    report["paired_median_us"] = 1000 * rounds["low_bit"]
    report["full_relative_l2_vs_shared"] = 0.0 if torch.equal(output, shared_output) else relative_l2(output, shared_output)
    if not report["full_relative_l2_vs_shared"] < 0.01:
        raise AssertionError(f"MoE output differs from the shared path: {report}")
    ids.copy_(ids.flip(-1).add(47).remainder(experts))
    graph.replay()
    report["new_routes_relative_l2"] = check(output[points], pipeline_reference(ids.reshape(-1)[points]))
    results["special_pipeline"] = report
    results["shared_pipeline"] = shared_report
    if rows > 1 and probe_tiles == "routing":
        def gather():
            token = routes.long() // top_k
            return codes.index_select(0, token), scales.index_select(0, token)

        gathered, gather_graph, _ = graph_run(gather, repeats)
        for block_rows in (4, 8, 16):
            packed, packed_graph, _ = graph_run(
                lambda: expand_expert_input(codes, scales, routes, top_k, block_rows=block_rows), repeats,
            )
            if not all(torch.equal(a, b) for a, b in zip(gathered, packed)):
                raise AssertionError(f"expert input expansion changed codes or scales for {block_rows} rows")
            latency = time_pair(torch.cuda, gather_graph.replay, packed_graph.replay, 4, repeats)
            results[f"routing_{block_rows}_rows"] = {"gather_us": latency["fp16"] * 1000,
                                                    "kernel_us": latency["low_bit"] * 1000, "exact": True}
    elif rows > 1 and probe_tiles == "epilogue":
        results["epilogue_gate"] = compare_dot_epilogue(
            expanded, gate_weight, expanded_scales, gate_scale, None, gate_offsets, sizes,
            block_shape=PREFILL_GATE_BLOCK_SHAPE, dtype=dtype, repeats=repeats,
            num_stages=PREFILL_GATE_STAGES, num_warps=PREFILL_GATE_WARPS,
        )
        results["epilogue_down"] = compare_dot_epilogue(
            hidden, down_weight, hidden_scale, down_scale, routes, offsets, sizes,
            block_shape=PREFILL_DOWN_BLOCK_SHAPE, dtype=dtype, repeats=repeats,
        )
    elif rows > 1 and probe_tiles:
        control = ((128, 128, 64), 1, 4, False, False)
        if probe_tiles == "loads":
            variants = (control, control)
        elif probe_tiles == "full-loads":
            variants = (
                control,
                ((128, 128, 32), 1, 4, False, False),
                ((128, 128, 128), 1, 4, False, False),
                ((128, 128, 64), 2, 4, False, False),
                ((128, 128, 64), 3, 4, False, False),
                ((128, 128, 64), 1, 4, False, True),
            )
        elif probe_tiles == "wide":
            variants = (control, ((64, 256, 64), 1, 4, False, False), ((128, 256, 64), 1, 8, False, False))
        else:
            variants = (
                control,
                ((128, 128, 32), 1, 4, False, False),
                ((128, 128, 64), 1, 8, False, False),
                ((128, 128, 64), 2, 4, False, False),
                ((128, 128, 64), 1, 4, True, False),
                ((128, 128, 64), 1, 4, False, True),
            )
        # Captured graphs reuse the same device addresses during every replay.
        probe_offsets = {128: offsets, PREFILL_GATE_BLOCK_SHAPE[0]: gate_offsets}
        gate_weight_n_last = native_gate_weight.transpose(-1, -2)
        down_weight_n_last = native_down_weight.transpose(-1, -2)
        controls = {}
        for index, (block_shape, stages, warps, column_major_tiles, weight_n_contiguous) in enumerate(variants):
            for name, x, w, w_n_last, xs, ws, scatter, expected, sample_rows, shared in (
                ("gate", expanded, gate_weight, gate_weight_n_last, expanded_scales, gate_scale, None, expected_gate,
                 inverse[points], gate),
                ("down", hidden, down_weight, down_weight_n_last, hidden_scale, down_scale, routes, expected_down,
                 points, shared_down_output),
            ):
                read_full_tiles = probe_tiles == "full-loads" or (probe_tiles == "loads" and index == 1)
                shape = block_shape
                trial_warps = warps
                if probe_tiles in ("loads", "full-loads"):
                    current = PREFILL_GATE_BLOCK_SHAPE if name == "gate" else PREFILL_DOWN_BLOCK_SHAPE
                    shape = (*current[:2], block_shape[2])
                    if name == "gate":
                        trial_warps = PREFILL_GATE_WARPS
                block_m, block_n, block_k = shape
                if block_m not in probe_offsets:
                    probe_offsets[block_m] = expert_row_tiles(sizes, block_m=block_m)
                bounds = probe_offsets[block_m]
                resources = {"record_io_lowering": True} if read_full_tiles or probe_tiles == "loads" else {}
                trial_weight = w_n_last if weight_n_contiguous else w

                def blocked():
                    return blocked_expert_gemm(x, trial_weight, xs, ws, bounds, output_dtype=dtype,
                                               block_shape=shape, num_stages=stages, num_warps=trial_warps,
                                               output_routes=scatter, resources=resources,
                                               column_major_tiles=column_major_tiles, read_full_tiles=read_full_tiles)

                order = "_column_major" if column_major_tiles else ""
                layout = "_weight_n_contiguous" if weight_n_contiguous else ""
                loads = "_full_loads" if read_full_tiles else ""
                label = f"blocked_{name}_{block_m}x{block_n}x{block_k}_s{stages}_w{trial_warps}{order}{layout}{loads}"
                try:
                    out, candidate_graph, report = graph_run(blocked, repeats)
                except Exception as error:
                    backend_pass_failed = type(error) is RuntimeError and str(error) == "PassManager::run failed"
                    compile_error = backend_pass_failed or type(error).__name__ in (
                        "CompilationError", "MLIRCompilationError", "OutOfResources", "PTXASError",
                    )
                    if name not in controls or not compile_error:
                        raise
                    results[label] = {"passed": False, "compile_error": str(error)}
                    continue
                report.update(resources)
                report["relative_l2"] = relative_l2(out[sample_rows].cpu(), expected)
                if name not in controls:
                    error = 0.0 if torch.equal(out, shared) else relative_l2(out, shared)
                    report["full_relative_l2_vs_shared"] = error
                    if not error < 0.01 or not report["relative_l2"] < 0.01:
                        raise AssertionError(f"{name} control failed the reference check: {report}")
                    controls[name] = out, out.clone(), candidate_graph
                else:
                    control_output, control_reference, control_graph = controls[name]
                    error = 0.0 if torch.equal(out, control_reference) else relative_l2(out, control_reference)
                    report["full_relative_l2_vs_control"] = error
                    if not error < 0.01 or not report["relative_l2"] < 0.01:
                        mismatch = torch.nonzero((out != control_reference).any(dim=1)).flatten()
                        report["mismatched_rows"] = mismatch.numel()
                        report["first_mismatched_rows"] = mismatch[:8].cpu().tolist()
                        report.pop("median_us")
                        report.pop("samples_us")
                        report["passed"] = False
                        results[label] = report
                        continue
                    paired = time_pair(torch.cuda, control_graph.replay, candidate_graph.replay, 4, repeats)
                    if not torch.equal(control_output, control_reference):
                        raise RuntimeError(f"{name} control output changed during graph replay")
                    report["paired_control_us"] = 1000 * paired["fp16"]
                    report["paired_median_us"] = 1000 * paired["low_bit"]
                report["passed"] = True
                results[label] = report
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", choices=(1, 8192), default=(1, 8192))
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--probe-tiles", nargs="?", const="locality",
                        choices=("locality", "wide", "epilogue", "loads", "full-loads", "routing"))
    parser.add_argument("--output", type=Path, default=Path("/reports/moe.json"))
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.manual_seed(20261203)
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(20261203)
    report = {}
    for rows in args.rows:
        report[rows] = check_workload(rows, args.repeats, rng, probe_tiles=args.probe_tiles)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(rows, {name: {k: v for k, v in item.items() if k != "samples_us"}
                     for name, item in report[rows].items()}, flush=True)


if __name__ == "__main__":
    main()
