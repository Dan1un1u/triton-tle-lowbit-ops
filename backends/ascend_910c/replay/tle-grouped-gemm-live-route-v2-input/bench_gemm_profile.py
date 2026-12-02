"""Separate device work and replay overhead for native GEMM variants."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from bench_cann_gemm import integer_reference
from bench_gemm import K, N, PROJECTION, projection_weights


CALLS_PER_GRAPH = 32
ROUNDS = 32
SAMPLES_PROFILE = 3
ROW_COUNTS = (1, 8, 64, 128, 512, 8192)
PROFILE_ROWS = (1, 512, 8192)


def capture(call):
    for _ in range(3):
        output = call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(CALLS_PER_GRAPH):
            output = call()
    torch.npu.synchronize()
    return graph, output


def interleaved(graphs):
    items = tuple(graphs.items())
    samples = {name: [] for name, _ in items}
    event_pairs = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                   for _ in items]
    for index in range(ROUNDS):
        offset = index % len(items)
        order = items[offset:] + items[:offset]
        for (name, (graph, _)), (start, stop) in zip(order, event_pairs):
            start.record()
            graph.replay()
            stop.record()
        torch.npu.synchronize()
        for (name, _), (start, stop) in zip(order, event_pairs):
            samples[name].append(start.elapsed_time(stop) * 1000 / CALLS_PER_GRAPH)
    return samples


def profile(out, graph):
    api = torch_npu.profiler
    options = api._ExperimentalConfig(
        profiler_level=api.ProfilerLevel.Level2,
        aic_metrics=api.AiCMetrics.PipeUtilization,
        data_simplification=False,
    )
    with api.profile(activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
                     on_trace_ready=api.tensorboard_trace_handler(str(out)),
                     experimental_config=options) as record:
        for _ in range(SAMPLES_PROFILE):
            graph.replay()
            torch.npu.synchronize()
            record.step()
    source, = out.rglob("kernel_details.csv")
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    stats = defaultdict(list)
    for row in rows:
        stats[row["Name"]].append(float(row["Duration(us)"]))
    repetitions = CALLS_PER_GRAPH * SAMPLES_PROFILE
    assert len(rows) % repetitions == 0
    return {
        "csv": str(source.relative_to(out.parent)),
        "sha256": sha256(source.read_bytes()).hexdigest(),
        "kernel_count": len(rows),
        "nodes_per_call": len(rows) // repetitions,
        "device_mean_us_per_call": sum(sum(values) for values in stats.values()) / repetitions,
        "phases": {name: {"count": len(values), "mean_us_per_call": sum(values) / repetitions}
                   for name, values in stats.items()},
    }


def measure(out, rows, gen, wi, ws, wq, wf):
    x_cpu = torch.randn((rows, K), generator=gen).half()
    x = x_cpu.npu()
    sw = ws.reshape(-1).npu()
    sw_half = ws.reshape(-1).half().npu()
    a, sa = torch_npu.npu_dynamic_quant(x)

    def matmul(codes, scale):
        return torch_npu.npu_quant_matmul(codes, wq, sw, pertoken_scale=scale,
                                         output_dtype=torch.float16)

    def full():
        return matmul(*torch_npu.npu_dynamic_quant(x))

    calls = {
        "fp16": lambda: torch_npu.npu_linear(x, wf),
        "w8a8_ready": lambda: matmul(a, sa),
        "w8a8_complete": full,
        "w8a16": lambda: torch_npu.npu_weight_quant_batchmatmul(x, wq, sw_half),
    }
    graphs = {}
    for name, call in calls.items():
        print("FLAGOS_GEMM_GRAPH_CAPTURE", rows, name, flush=True)
        graphs[name] = capture(call)
    same_quantization = integer_reference(a, sa, wi, ws).float()
    float_weight = (wi.float() * ws.half().float()).half().float()
    weight_only = (x_cpu.float() @ float_weight.t()).half().float()
    accuracy = {}
    for name, (graph, dest) in graphs.items():
        graph.replay()
        torch.npu.synchronize()
        assert dest.shape == (rows, N) and dest.dtype == torch.float16
        if name == "fp16":
            continue
        expected = weight_only if name == "w8a16" else same_quantization
        err = (dest.cpu().float() - expected).norm().item() / expected.norm().item()
        assert err < 0.01, (rows, name, err)
        accuracy[name] = err
    assert torch.equal(graphs["w8a8_ready"][1], graphs["w8a8_complete"][1])
    samples = interleaved(graphs)
    medians = {name: median(values) for name, values in samples.items()}
    speeds = {name: medians["fp16"] / value for name, value in medians.items() if name != "fp16"}
    result = {"shape_mnk": [rows, N, K], "same_precision_relative_l2": accuracy,
              "median_us": medians, "speedup": speeds, "samples_us": samples, "profile": {}}
    if rows in PROFILE_ROWS:
        for name, (graph, _) in graphs.items():
            result["profile"][name] = profile(out / f"m{rows}-{name}", graph)
    return result


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(20261127)
    wi, ws, wf = projection_weights(args, gen)
    wq = wi.t().contiguous().npu()
    wf = wf.contiguous().npu()
    report = {"projection": PROJECTION, "weights": "published float and INT8 model tensors",
              "activations": "seeded FP16", "weight_format": "ND", "device": torch.npu.get_device_name(0),
              "calls_per_replay": CALLS_PER_GRAPH, "graph_rounds": ROUNDS, "rows": []}
    for rows in ROW_COUNTS:
        result = measure(args.output.parent, rows, gen, wi, ws, wq, wf)
        report["rows"].append(result)
        print("FLAGOS_GEMM_GRAPH_RESULT", rows, result["median_us"], result["speedup"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8-checkpoint", type=Path, required=True)
    parser.add_argument("--float-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
