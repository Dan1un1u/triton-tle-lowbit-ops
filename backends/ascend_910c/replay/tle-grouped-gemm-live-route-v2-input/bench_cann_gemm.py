"""Measure official CANN W8A8 and FP16 on the same Qwen expert projection."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from bench_gemm import K, N, PROJECTION, latency_samples, projection_weights


ROUNDS = 48
ROW_COUNTS = (1, 8, 64, 128, 512, 8192)
NZ = 29


def capture(call):
    for _ in range(3):
        output = call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = call()
    torch.npu.synchronize()
    return graph, output


def graph_timings(graphs):
    items = list(graphs.items())
    samples = {arm: [] for arm, _ in items}
    for round_id in range(ROUNDS):
        offset = round_id % len(items)
        events = {}
        torch.npu.synchronize()
        for name, (graph, _) in items[offset:] + items[:offset]:
            start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            graph.replay()
            stop.record()
            events[name] = start, stop
        torch.npu.synchronize()
        for name, (start, stop) in events.items():
            samples[name].append(start.elapsed_time(stop) * 1000)
    return samples


def integer_reference(codes, scale, host_weight, host_scale):
    codes = codes.cpu().contiguous()
    scale = scale.cpu().float().reshape(-1, 1)
    right = host_weight.t().contiguous()
    if codes.shape[0] > 16:
        try:
            accum = torch._int_mm(codes, right)
        except RuntimeError:
            accum = codes.int() @ right.int()
    else:
        accum = codes.int() @ right.int()
    return (accum.float() * scale * host_scale.t()).half()


def measure_shape(args, generator, host_weight, host_scale, weight_quant, weight_float, rows):
    print("FLAGOS_CANN_GEMM_SHAPE", rows, flush=True)
    x = torch.randn((rows, K), generator=generator, dtype=torch.float32).half().npu()
    weight_scale = host_scale.flatten().contiguous().npu()
    x_quant, row_scale = torch_npu.npu_dynamic_quant(x)

    def quantized_gemm(a, sx, w):
        return torch_npu.npu_quant_matmul(a, w, weight_scale, pertoken_scale=sx,
                                         output_dtype=torch.float16)

    def quantize_and_gemm(w):
        a, sx = torch_npu.npu_dynamic_quant(x)
        return quantized_gemm(a, sx, w)

    calls = {}
    calls["fp16_nd"] = lambda: torch_npu.npu_linear(x, weight_float["nd"])
    calls["fp16_nz"] = lambda: torch_npu.npu_linear(x, weight_float["nz"])
    for form, w in weight_quant.items():
        calls["w8a8_" + form + "_ready"] = lambda w=w: quantized_gemm(x_quant, row_scale, w)
        calls["w8a8_" + form + "_complete"] = lambda w=w: quantize_and_gemm(w)
    graphs, available, unavailable = {}, {}, {}
    eager_errors = {}
    reference = integer_reference(x_quant, row_scale, host_weight, host_scale).float()
    norm = reference.norm()
    for name, call in calls.items():
        print("FLAGOS_CANN_GEMM_ARM", rows, name, flush=True)
        if "_nz" in name:
            try:
                output = call()
                torch.npu.synchronize()
            except RuntimeError as error:
                unavailable[name] = str(error)[-750:]
                continue
        else:
            graphs[name] = capture(call)
            graph, output = graphs[name]
            graph.replay()
            torch.npu.synchronize()
        available[name] = call
        assert output.shape == (rows, N) and output.dtype == torch.float16
        if name.startswith("w8a8_"):
            error = ((output.cpu().float() - reference).norm() / norm).item()
            assert error < 0.01, (rows, name, error)
            eager_errors[name] = error

    assert torch.equal(graphs["w8a8_nd_ready"][1], graphs["w8a8_nd_complete"][1])
    graph_samples = graph_timings(graphs)
    eager_samples = {name: latency_samples(call, torch.npu, warmup=12, repeats=ROUNDS)
                     for name, call in available.items()}
    result = {"shape_mnk": [rows, N, K], "same_quantization_relative_l2": eager_errors,
              "unavailable": unavailable, "timing": {}}
    for label, samples in (("aclgraph", graph_samples), ("eager", eager_samples)):
        medians = {arm: median(values) for arm, values in samples.items()}
        baseline = min((arm for arm in medians if arm.startswith("fp16")), key=medians.get)
        speeds = {arm: medians[baseline] / time for arm, time in medians.items() if arm.startswith("w8a8_")}
        result["timing"][label] = {
            "median_us": medians, "fastest_fp16_arm": baseline, "speedup_vs_fp16": speeds,
            "elapsed_le_83pct": {arm: medians[arm] <= .83 * medians[baseline] for arm in speeds},
            "samples_us": samples,
        }
    return result


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(20261127)
    wi, scale, wf = projection_weights(args, gen)
    w_int = wi.t().contiguous().npu()
    w_float = wf.contiguous().npu()
    quant = {"nd": w_int, "nz": torch_npu.npu_format_cast(w_int, NZ)}
    fp16 = {"nd": w_float, "nz": torch_npu.npu_format_cast(w_float, NZ)}
    report = {"projection": PROJECTION, "weights": "published INT8 and original checkpoint cast to FP16",
              "device": torch.npu.get_device_name(0), "torch": torch.__version__,
              "torch_npu": torch_npu.__version__, "samples_per_arm": ROUNDS,
              "quantization": "CANN dynamic per-token activations, per-output-channel weights",
              "activation_source": "seeded FP16 tensors", "timing": "interleaved ND ACLGraph replays; ND and NZ eager separately",
              "rows": []}
    for rows in ROW_COUNTS:
        result = measure_shape(args, gen, wi, scale, quant, fp16, rows)
        report["rows"].append(result)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        result_summary = {"shape_mnk": result["shape_mnk"], **{name: stage["speedup_vs_fp16"] for name, stage in result["timing"].items()}}
        print("FLAGOS_CANN_GEMM_RESULT", json.dumps(result_summary), flush=True)
    assert len(report["rows"]) == len(ROW_COUNTS)
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--int8-checkpoint", type=Path, required=True)
    cli.add_argument("--float-checkpoint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(cli.parse_args())
