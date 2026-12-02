"""Compare full decode gate/up after changing only NZ GEMM group metadata or tiling hints."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from bench_decode_gate_up import check, fixture, read_gate_up, timed_trace, write
from decode_gate_up import EXPERTS, INPUT, ROWS, WIDTH, active_rows, epilogue
import bench_gemm_profile as graph_bench


LAYERS = (0, 12, 24, 47)
SETS_PER_LAYER = 4
ARMS = ("prefix", "prefix_hint1", "indexed_ready", "indexed_complete")


@dataclass
class Case:
    weight: torch.Tensor
    channel: torch.Tensor
    x: torch.Tensor
    scale: torch.Tensor
    prefix: torch.Tensor
    group_pairs: torch.Tensor
    expected: tuple

    def dot(self, arm):
        if arm == "indexed_complete":
            pairs = active_rows(self.prefix)
        else:
            pairs = self.group_pairs
        index = arm.startswith("indexed_")
        hint = {"tuning_config": [1]} if arm == "prefix_hint1" else {}
        got, = torch_npu.npu_grouped_matmul(
            x=[self.x], weight=[self.weight],
            group_list=pairs if index else self.prefix,
            group_list_type=2 if index else 0, group_type=0, split_item=2,
            output_dtype=torch.int32, **hint
        )
        return got

    def run(self, arm):
        return epilogue(self.dot(arm), self.prefix, self.scale, self.channel)


def build(checkpoint):
    seed = torch.Generator().manual_seed(20261130)
    results = []
    for layer in LAYERS:
        weights, channels = read_gate_up(checkpoint, 0, layer)
        torch.npu.config.allow_internal_format = True
        w = torch_npu.npu_format_cast(weights.npu(), 29)
        assert torch_npu.get_npu_format(w) == 29
        torch.npu.config.allow_internal_format = False
        channel = channels.npu()
        experts = torch.randperm(EXPERTS, generator=seed)[:SETS_PER_LAYER * ROWS].reshape(SETS_PER_LAYER, ROWS)
        for choice in experts:
            choice = choice.sort().values
            row, expected = fixture(seed, choice, weights, channels)
            x, scale, prefix = (part.npu() for part in row)
            meta = torch.stack((choice, torch.ones_like(choice)), dim=1).contiguous().npu()
            results.append(Case(w, channel, x, scale, prefix, meta, expected))
        print("FLAGOS_GMM_GROUPS_LAYER", layer, flush=True)
    return results


def capture(cases, arm):
    cases[0].run(arm)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = [case.run(arm) for case in cases]
    graph.replay()
    torch.npu.synchronize()
    return graph, result


@torch.inference_mode()
def run(output, checkpoint):
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    pin = sha256((checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest()
    assert pin == "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"
    result = dict(completed=False, shape=[ROWS, INPUT, WIDTH * 2], rank=0, layers=LAYERS,
                  per_layer_route_sets=SETS_PER_LAYER, checkpoint_index_sha256=pin,
                  known_routes="seeded distinct expert IDs, same single activation across experts",
                  logical_weight_bytes=len(LAYERS) * SETS_PER_LAYER * ROWS * INPUT * WIDTH * 2,
                  arms={}, profiles={})
    schema = torch.ops.npu.npu_grouped_matmul.default._schema
    result["op_schema"] = str(schema)
    print("FLAGOS_GMM_GROUPS_SCHEMA", schema, flush=True)
    graph_bench.CALLS_PER_GRAPH = len(LAYERS) * SETS_PER_LAYER
    graph_bench.ROUNDS = 36
    cases = build(checkpoint)
    graphs = {}
    for arm in ARMS:
        try:
            if arm == "indexed_complete":
                for case in cases:
                    assert active_rows(case.prefix).cpu().equal(case.group_pairs.cpu())
            for case in cases:
                raw = case.dot(arm).cpu()
                assert raw.dtype == torch.int32 and raw.equal(case.expected[0])
            graph, out = capture(cases, arm)
            correct = [check(arm, y, case.expected, case.expected[1:]) for y, case in zip(out, cases, strict=True)]
            graphs[arm] = graph, out
            result["arms"][arm] = dict(raw_accumulator_exact=True,
                                       max_relative_l2=max(item["relative_l2"] for item in correct),
                                       exact_codes=sum(item["codes_equal_to_pytorch"] for item in correct),
                                       code_count=sum(item["num_codes"] for item in correct))
        except (AssertionError, RuntimeError, TypeError, ValueError) as issue:
            if arm == "prefix":
                raise
            result["arms"][arm] = dict(failure=str(issue)[-3200:])
        print("FLAGOS_GMM_GROUPS_CHECK", arm, result["arms"][arm], flush=True)
        write(output, result)
    samples = graph_bench.interleaved(graphs)
    for arm, values in samples.items():
        result["arms"][arm].update(median_us=median(values), samples_us=values)
    best = sorted(samples, key=lambda arm: result["arms"][arm]["median_us"])[0]
    result["timing_completed"] = True
    write(output, result)
    for arm in dict.fromkeys(("prefix", best)):
        result["profiles"][arm] = timed_trace(output.parent / arm, graphs[arm][0])
        write(output, result)
    result["completed"] = True
    write(output, result)
    print("FLAGOS_GMM_GROUPS_TIMING", {arm: median(values) for arm, values in samples.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    opts = parser.parse_args()
    run(opts.output, opts.checkpoint)
