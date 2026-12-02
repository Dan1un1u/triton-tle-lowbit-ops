"""Measure a native Vector tail on FP16 Gate/Up from actual model weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

import bench_gemm_profile as graph_bench
from bench_decode_gate_up import read_gate_up
from bench_gate_up_32k import fixture, profile, write
from bench_swiglu_fp16_quant import activate_reference, check, grouped_fp16
from swiglu_quant_native_runtime import NativeSwiGLU


ROUNDS = 32
LAYERS = (0, 47)


def vendor(values):
    return torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(values))


def paired(functions, expected, indices, rows):
    graphs = {}
    verify = {}
    for name, function in functions.items():
        graph, output = graph_bench.capture(function)
        graph.replay()
        torch.npu.synchronize()
        verify[name] = check(output, indices, expected, rows)
        graphs[name] = graph, output
    samples = graph_bench.interleaved(graphs)
    delta = [a - b for a, b in zip(samples["vendor"], samples["aiv_fused"], strict=True)]
    stats = dict(
        checks=verify, samples_us=samples, medians_us={name: median(values) for name, values in samples.items()},
        paired_saved_us=median(delta), wins=sum(x > 0 for x in delta),
    )
    return graphs, stats


def run_case(out, rank, item, checkpoint, native, batch_multiplier):
    layer = item["layer"]
    weight, scales = read_gate_up(checkpoint, rank, layer)
    (input_codes, token, ends), indices, _ = fixture(item["expert_counts"], layer, weight, scales)
    if batch_multiplier > 1:
        input_codes = input_codes.repeat_interleave(batch_multiplier, dim=0)
        token = token.repeat_interleave(batch_multiplier)
        ends = ends * batch_multiplier
        indices = (indices[:, None] * batch_multiplier + torch.arange(batch_multiplier)).flatten()
    codes, token, ends, indices, scales = (t.npu() for t in (input_codes, token, ends, indices, scales.float()))
    torch.npu.config.allow_internal_format = True
    try:
        weights = torch_npu.npu_format_cast(weight.npu(), 29)
    finally:
        torch.npu.config.allow_internal_format = False
    assert torch_npu.get_npu_format(weights) == 29

    def gate():
        return grouped_fp16(codes, weights, scales, token, ends)

    hidden = gate()
    rows = hidden.shape[0]
    expected = activate_reference(hidden.index_select(0, indices).cpu())
    selected = hidden.index_select(0, indices[:15]).cpu()
    edge_cpu = torch.cat((torch.zeros((1, 768), dtype=torch.float16), selected))
    assert edge_cpu.shape[0] == 16
    edge = edge_cpu.npu()
    edge_ids = torch.arange(16, device=edge.device)
    result = dict(layer=layer, rank=rank, rows=rows, reference_rows=indices.numel(),
                  boundary="INT8 Gate/Up activation and scales to INT8 SwiGLU activation and scale")
    edge_ref = activate_reference(edge_cpu)
    edge_results = {}
    for name, tail in (("vendor", vendor), ("aiv_fused", native)):
        output = tail(edge)
        assert output[0][0].count_nonzero().item() == 0 and output[1][0].item() == 0.0
        edge_results[name] = check(output, edge_ids, edge_ref, 16)
    result["edge"] = edge_results
    print("FLAGOS_SWIGLU_NATIVE_CASE", layer, rows, edge_results, flush=True)
    _, result["tail"] = paired(
        dict(vendor=lambda: vendor(hidden), aiv_fused=lambda: native(hidden)), expected, indices, rows)
    if any(not data["relative_l2"] < .01 for data in result["tail"]["checks"].values()):
        raise AssertionError(result["tail"]["checks"])
    graphs, result["complete"] = paired(
        dict(vendor=lambda: vendor(gate()), aiv_fused=lambda: native(gate())), expected, indices, rows)
    print("FLAGOS_SWIGLU_NATIVE_TIMING", layer, rows, result["complete"]["medians_us"],
          result["complete"]["paired_saved_us"], flush=True)
    if batch_multiplier == 4:
        result["profiles"] = {name: profile(graph, out / f"layer{layer}-{name}", "PipeUtilization")
                              for name, (graph, _) in graphs.items()}
    return result


@torch.inference_mode()
def main(args):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.npu.config.allow_internal_format = False
    config = json.loads(args.cases.read_bytes())
    assert sha256((args.checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest() == config[
        "checkpoint_index_sha256"]
    native = NativeSwiGLU("/result/swiglu-quant.o")
    graph_bench.CALLS_PER_GRAPH = 1
    graph_bench.ROUNDS = ROUNDS
    report = dict(completed=False, cases=[], rounds=ROUNDS, binary_sha256=sha256(native.binary).hexdigest(),
                  checkpoint_sha256=config["checkpoint_index_sha256"],
                  source="Pinned model gate weights and recorded 8K route counts; expanded shape at 32K")
    for layer in LAYERS:
        item, = [candidate for candidate in config["cases"] if candidate["layer"] == layer]
        for multiplier in ((1, 4) if layer == 0 else (4,)):
            report["cases"].append(run_case(args.output.parent, 0, item, args.checkpoint, native, multiplier))
            write(args.output, report)
    report["completed"] = True
    write(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    main(parser.parse_args())
