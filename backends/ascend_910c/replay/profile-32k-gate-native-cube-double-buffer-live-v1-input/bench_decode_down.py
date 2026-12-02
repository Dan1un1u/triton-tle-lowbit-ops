"""Compare hot weights with a 288 MiB expert read set and record device traffic counters."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import torch
import torch_npu
from safetensors import safe_open

import bench_gemm_profile as graph_bench
from decode_down import EXPERTS, K, N, SLOTS, project, tail


LAYERS = tuple(range(0, 48, 4))
TILES = {"route_ids64": 64, "route_ids128": 128, "route_ids256": 256}
MODES = ("cann", "raw_triton_tail", *TILES)


def load_layer(checkpoint, manifest, layer):
    shards = defaultdict(list)
    for expert in range(EXPERTS):
        key = f"model.layers.{layer}.mlp.experts.{expert}.down_proj"
        for suffix in ("weight", "weight_scale"):
            name = key + "." + suffix
            shards[manifest[name]].append((expert, suffix, name))
    weights = torch.empty((EXPERTS, K, N), dtype=torch.int8)
    scales = torch.empty((EXPERTS, N), dtype=torch.bfloat16)
    for file, entries in shards.items():
        with safe_open(checkpoint / file, framework="pt", device="cpu") as shard:
            for expert, suffix, name in entries:
                value = shard.get_tensor(name)
                if suffix == "weight":
                    weights[expert].copy_(value[:, :K].T)
                else:
                    scales[expert].copy_(value.view(N))
    return weights, scales


def host_fixture(gen, choices, weights, scales):
    x = torch.randn((SLOTS, K), generator=gen) * (torch.rand(SLOTS, 1, generator=gen) + 0.25)
    scale = x.abs().amax(1) / 127.0
    codes = (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    prob = torch.rand((1, SLOTS), generator=gen)
    prob[0, 0] = 0
    prob = (prob / prob.sum(-1, keepdim=True)).bfloat16()
    selected, _ = torch.sort(choices)
    prefix = choices.bincount(minlength=EXPERTS).cumsum(0)
    order = choices.argsort().argsort().int()
    return (codes, prefix, order, scale, prob, choices.int().contiguous()), reference(codes, order, scale, prob, weights, scales, selected)


def reference(codes, order, row_scale, prob, weights, scales, experts):
    acc = torch.cat([codes[i:i+1].int() @ weights[e].int() for i, e in enumerate(experts.tolist())])
    rows = (acc.float() * row_scale[:, None] * scales[experts].float()).bfloat16()
    output = (rows[order.long()].float() * prob.reshape(-1, 1).float()).sum(0, keepdim=True).bfloat16()
    return rows, output


@dataclass
class Fixture:
    weight: torch.Tensor
    channels: torch.Tensor
    inputs: tuple
    reference: tuple

    def __call__(self, arm):
        codes, prefix, order, scale, prob, experts = self.inputs
        values = project(codes, self.weight, prefix, scale, self.channels, raw=arm != "cann")
        if arm == "cann":
            return torch_npu.npu_moe_token_unpermute(permuted_tokens=values, sorted_indices=order, probs=prob)
        return tail(values, prefix, order, scale, self.channels, prob, raw=True,
                    expert_ids=experts if arm in TILES else None, tile=TILES.get(arm, 128))


def error(actual, expected):
    output = actual.cpu().float()
    ref = expected.float()
    assert output.shape == ref.shape and torch.isfinite(output).all()
    return {"relative_l2": ((output - ref).norm() / ref.norm()).item(),
            "exact": int(output.eq(ref).sum()), "elements": output.numel()}


def capture(fixtures, arm):
    for call in fixtures[:3]:
        call(arm)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = [call(arm) for call in fixtures]
    graph.replay()
    torch.npu.synchronize()
    return graph, outputs


def trace(root, graph, metrics, count):
    api = torch_npu.profiler
    conf = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level2,
                                  aic_metrics=getattr(api.AiCMetrics, metrics), data_simplification=False)
    repeat = 2
    with api.profile(activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
                     schedule=api.schedule(wait=0, warmup=0, active=repeat, repeat=1),
                     on_trace_ready=api.tensorboard_trace_handler(str(root)), experimental_config=conf) as prof:
        for _ in range(repeat):
            graph.replay()
            torch.npu.synchronize()
            prof.step()
    path, = root.rglob("kernel_details.csv")
    durations = defaultdict(float)
    counters = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["Name"]
            durations[name] += float(row["Duration(us)"]) / (repeat * count)
            for field, value in row.items():
                if any(term in field.lower() for term in ("mte2", "mte3", "_mac_", "datas(kb)")):
                    try:
                        counters[name][field].append(float(value))
                    except (ValueError, TypeError):
                        continue
    return {"csv": str(path.relative_to(root.parent)), "sha256": sha256(path.read_bytes()).hexdigest(),
            "phases_us": dict(durations),
            "mean_counters": {name: {key: mean(values) for key, values in group.items()}
                              for name, group in counters.items()}}


def benchmark(fixtures, modes, report, name):
    result = {"samples": {}, "check": {}}
    graphs = {}
    for arm in modes:
        print("FLAGOS_DOWN_CAPTURE", name, arm, flush=True)
        try:
            graph, outputs = capture(fixtures, arm)
            checks = [error(output, case.reference[1]) for output, case in zip(outputs, fixtures)]
            assert max(c["relative_l2"] for c in checks) < 0.01, (arm, checks[:2])
            result["check"][arm] = checks
            graphs[arm] = graph, outputs
        except Exception as exc:
            if arm == "cann":
                raise
            report["failures"][name + ":" + arm] = str(exc).splitlines()[-20:]
            print("FLAGOS_DOWN_FAILURE", name, arm, report["failures"][name + ":" + arm], flush=True)
    graph_bench.CALLS_PER_GRAPH = len(fixtures)
    graph_bench.ROUNDS = 48
    times = graph_bench.interleaved(graphs)
    result["samples"] = times
    result["median_us"] = {arm: median(vals) for arm, vals in times.items()}
    report[name] = result
    print("FLAGOS_DOWN_TIMING", name, result["median_us"], flush=True)
    return graphs


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1
    assert (torch.ones(1, device="npu") + 1).cpu().tolist() == [2.0]
    host = args.checkpoint / "model.safetensors.index.json"
    manifest = json.loads(host.read_text())["weight_map"]
    report = {"shape": [SLOTS, K, N], "layers": LAYERS, "failures": {}, "profiles": {},
              "rank": 0, "physical_device": 2, "checkpoint_index_sha256": sha256(host.read_bytes()).hexdigest(),
              "weight_bytes_per_token_layer": SLOTS * K * N}
    gen = torch.Generator().manual_seed(20261130)
    weights, scales = load_layer(args.checkpoint, manifest, LAYERS[0])
    torch.npu.config.allow_internal_format = True
    w = torch_npu.npu_format_cast(weights.npu(), 29)
    assert torch_npu.get_npu_format(w) == 29
    torch.npu.config.allow_internal_format = False
    scale = scales.npu()
    choice = torch.randperm(EXPERTS, generator=gen)[:SLOTS]
    first, truth = host_fixture(gen, choice, weights, scales)
    alternate, alt_ref = host_fixture(gen, torch.arange(EXPERTS - 1, EXPERTS - SLOTS - 1, -1), weights, scales)
    case = Fixture(w, scale, tuple(t.npu() for t in first), truth)
    hot_graphs = benchmark([case] * 48, MODES, report, "hot")
    report["same_graph_update_and_restore"] = {}
    for arm, (graph, output) in hot_graphs.items():
        arm_result = []
        for values, ref in ((alternate, alt_ref), (first, truth)):
            for dst, src in zip(case.inputs, values):
                dst.copy_(src)
            graph.replay()
            torch.npu.synchronize()
            checked = error(output[-1], ref[1])
            assert checked["relative_l2"] < 0.01, (arm, checked)
            arm_result.append(checked)
        report["same_graph_update_and_restore"][arm] = arm_result
    selected_modes = tuple(hot_graphs)
    del hot_graphs
    write(args.output, report)
    stream = []
    for layer in LAYERS:
        if layer == LAYERS[0]:
            w, scale = case.weight, case.channels
        else:
            weights, scales = load_layer(args.checkpoint, manifest, layer)
            torch.npu.config.allow_internal_format = True
            w = torch_npu.npu_format_cast(weights.npu(), 29)
            torch.npu.config.allow_internal_format = False
            scale = scales.npu()
        ordered = torch.randperm(EXPERTS, generator=gen)
        for group in ordered[:32].view(4, SLOTS):
            inputs, expected = host_fixture(gen, group, weights, scales)
            stream.append(Fixture(w, scale, tuple(t.npu() for t in inputs), expected))
    graphs = benchmark(stream, selected_modes, report, "stream")
    report["stream_logical_weight_bytes"] = len(stream) * SLOTS * K * N
    report["timing_completed"] = True
    write(args.output, report)
    fastest = min((arm for arm in graphs if arm != "cann"), key=lambda arm: report["stream"]["median_us"][arm],
                  default="cann")
    probes = dict.fromkeys(("cann", "raw_triton_tail", fastest, min(TILES, key=lambda name: report["stream"]["median_us"].get(name, float("inf")))))
    for arm in probes:
        if arm not in graphs:
            continue
        graph, _ = graphs[arm]
        for mode in ("MemoryAccess", "PipeUtilization"):
            key = arm + "-" + mode
            try:
                report["profiles"][key] = trace(args.output.parent / key, graph, mode, len(stream))
            except (RuntimeError, ValueError, AttributeError) as issue:
                report["profiles"][key] = {"error": str(issue).splitlines()[-10:]}
            write(args.output, report)
    report["completed"] = True
    write(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    run(parser.parse_args())
