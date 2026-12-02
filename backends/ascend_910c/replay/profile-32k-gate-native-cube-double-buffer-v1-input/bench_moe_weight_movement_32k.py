"""Measure hot and rolling experts through the 910C graph decode MoE path."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

import bench_gemm_profile as graph_bench
from bench_decode_down import error, load_layer, reference, trace
from bench_decode_gate_up import check, fixture, read_gate_up, write
from bench_decode_gmm_groups_32k import Case as Gate
from decode_down import K, N, project, tail
from decode_gate_up import EXPERTS, INPUT, ROWS, WIDTH


LAYERS = (0, 12, 24, 47)
PER_LAYER = 4
ROUNDS = 48
EXPERT_BYTES = K * N
CHECKPOINT = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"


@dataclass
class Block:
    gate: Gate
    down_weight: torch.Tensor
    down_scales: torch.Tensor
    order: torch.Tensor
    probability: torch.Tensor
    ids: torch.Tensor
    expert_offsets: tuple
    expected: torch.Tensor

    def run(self, full, prefetch_stream):
        if prefetch_stream is not None:
            compute = torch.npu.current_stream()
            prefetch_stream.wait_stream(compute)
            with torch.npu.stream(prefetch_stream):
                for offset in self.expert_offsets:
                    torch_npu.npu_prefetch(self.down_weight, self.gate.x, EXPERT_BYTES, offset=offset)
        codes, scales = self.gate.run("prefix")
        if not full:
            return codes, scales
        if prefetch_stream is not None:
            compute.wait_stream(prefetch_stream)
        raw = project(codes, self.down_weight, self.gate.prefix, scales, self.down_scales, raw=True)
        return tail(raw, self.gate.prefix, self.order, scales, self.down_scales, self.probability,
                    raw=True, expert_ids=self.ids, tile=256)


def build(checkpoint, weights_map):
    rng = torch.Generator().manual_seed(20261130)
    blocks = []
    for layer in LAYERS:
        gate_weights, gate_scales = read_gate_up(checkpoint, 0, layer)
        down_weights, down_scales = load_layer(checkpoint, weights_map, layer)
        torch.npu.config.allow_internal_format = True
        gate_nz = torch_npu.npu_format_cast(gate_weights.npu(), 29)
        down_nz = torch_npu.npu_format_cast(down_weights.npu(), 29)
        assert torch_npu.get_npu_format(gate_nz) == torch_npu.get_npu_format(down_nz) == 29
        assert down_nz.untyped_storage().nbytes() == EXPERTS * EXPERT_BYTES
        torch.npu.config.allow_internal_format = False
        gate_scale = gate_scales.npu()
        down_scale = down_scales.npu()
        ids_per_case = torch.randperm(EXPERTS, generator=rng)[:PER_LAYER * ROWS].reshape(PER_LAYER, ROWS)
        for unsorted in ids_per_case:
            ids = unsorted.sort().values
            row, expected_gate = fixture(rng, ids, gate_weights, gate_scales)
            x, scale, prefix = (part.npu() for part in row)
            order = torch.arange(ROWS, dtype=torch.int32)
            prob = torch.rand((1, ROWS), generator=rng)
            prob = (prob / prob.sum()).bfloat16()
            _, expected = reference(expected_gate[1], order, expected_gate[2], prob, down_weights, down_scales, ids)
            offsets = tuple(int(expert) * EXPERT_BYTES for expert in ids)
            assert all(0 <= offset <= (EXPERTS - 1) * EXPERT_BYTES for offset in offsets)
            blocks.append(Block(Gate(gate_nz, gate_scale, x, scale, prefix, None, expected_gate),
                                down_nz, down_scale, order.npu(), prob.npu(), ids.int().npu(), offsets, expected))
        print("FLAGOS_MOE_WEIGHT_LAYER", layer, flush=True)
    return blocks


def capture(blocks, full, prefetch_stream=None):
    blocks[0].run(full, prefetch_stream)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = [block.run(full, prefetch_stream) for block in blocks]
    graph.replay()
    torch.npu.synchronize()
    return graph, output


def profile(output, report, graphs):
    for name, (graph, _) in graphs.items():
        report["profiles"][name] = {}
        for metric in ("MemoryAccess", "PipeUtilization", "L2Cache"):
            if not hasattr(torch_npu.profiler.AiCMetrics, metric):
                continue
            path = output.parent / f"{name}-{metric}"
            report["profiles"][name][metric] = trace(path, graph, metric, len(LAYERS) * PER_LAYER)
            write(output, report)


@torch.inference_mode()
def evaluate(output, checkpoint):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.npu.config.allow_internal_format = False
    manifest = (checkpoint / "model.safetensors.index.json").read_bytes()
    assert sha256(manifest).hexdigest() == CHECKPOINT
    blocks = build(checkpoint, json.loads(manifest)["weight_map"])
    graph_bench.CALLS_PER_GRAPH = len(blocks)
    graph_bench.ROUNDS = ROUNDS
    report = dict(completed=False, baseline_completed=False, layers=LAYERS, rounds=ROUNDS,
                  checkpoint_index_sha256=CHECKPOINT, source="rank-0 W8A8 checkpoint, seeded activations and routes",
                  shapes=dict(gate_up=[ROWS, INPUT, WIDTH * 2], down=[ROWS, K, N]),
                  weight_read_set_bytes=dict(hot_w13=ROWS * INPUT * 2 * WIDTH, hot_w2=ROWS * EXPERT_BYTES,
                      rolling_w13=len(blocks) * ROWS * INPUT * 2 * WIDTH, rolling_w2=len(blocks) * ROWS * EXPERT_BYTES),
                  checks={}, medians_us={}, samples_us={}, profiles={})
    hot = [blocks[0]] * len(blocks)
    arms = {"hot_gate": (hot, False), "rolling_gate": (blocks, False),
            "hot_full": (hot, True), "rolling_full": (blocks, True)}
    graphs = {}
    for name, (selected, full) in arms.items():
        print("FLAGOS_MOE_WEIGHT_CAPTURE", name, flush=True)
        graph, result = capture(selected, full)
        if full:
            l2 = max(error(y, block.expected)["relative_l2"] for y, block in zip(result, selected, strict=True))
        else:
            l2 = max(check(name, y, block.gate.expected, block.gate.expected[1:])["relative_l2"]
                     for y, block in zip(result, selected, strict=True))
        assert l2 < 0.01, (name, l2)
        report["checks"][name] = {"max_pytorch_relative_l2": l2}
        graphs[name] = graph, result
        write(output, report)
    report["samples_us"] = graph_bench.interleaved(graphs)
    report["medians_us"] = {name: median(times) for name, times in report["samples_us"].items()}
    report["baseline_completed"] = True
    write(output, report)
    print("FLAGOS_MOE_WEIGHT_BASELINE", report["medians_us"], flush=True)
    profile(output, report, graphs)
    report["baseline_profile_completed"] = True
    write(output, report)

    # This test has the expert IDs before graph capture and prefetches only their W2 tiles.
    # Production has the IDs after TopK, so any speedup would still need a device-side implementation.
    helper = torch.npu.Stream()
    graph, selected = capture(blocks, True, helper)
    baseline = graphs["rolling_full"][1]
    assert all(torch.equal(a, b) for a, b in zip(selected, baseline, strict=True))
    report["checks"]["rolling_prefetch_w2"] = {"exact_to_rolling_full": True,
        "max_pytorch_relative_l2": report["checks"]["rolling_full"]["max_pytorch_relative_l2"]}
    experiment = {"rolling_full": graphs["rolling_full"], "rolling_prefetch_w2": (graph, selected)}
    pair = graph_bench.interleaved(experiment)
    report["prefetch_ab_samples_us"] = pair
    report["prefetch_ab_median_us"] = {name: median(samples) for name, samples in pair.items()}
    write(output, report)
    print("FLAGOS_MOE_WEIGHT_PREFETCH", report["prefetch_ab_median_us"], flush=True)
    profile(output, report, {"rolling_prefetch_w2": experiment["rolling_prefetch_w2"]})
    report["completed"] = True
    write(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.output, args.checkpoint)
