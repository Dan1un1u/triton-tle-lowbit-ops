"""Benchmark fused SwiGLU and quantization with the W8A8 prefill gate output."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
from triton.compiler.errors import CompilationError, MLIRCompilationError

import bench_gemm_profile as graph_bench
from bench_decode_gate_up import read_gate_up
from bench_gate_up_32k import fixture, profile, relative_l2, write
from swiglu_fp16_quant import swiglu_fp16_quant


def activate_reference(preactivation):
    gate, up = preactivation.float().chunk(2, dim=-1)
    activation = (torch.nn.functional.silu(gate) * up).half().float()
    scale = activation.abs().amax(dim=1) / 127.0
    quant = (activation / torch.where(scale > 0, scale, 1)[:, None]).round().clamp(-127, 127)
    return preactivation, quant.to(torch.int8), scale


def check(output, indices, truth, rows):
    codes, scales = output
    assert codes.shape == (rows, 384) and codes.dtype == torch.int8
    assert scales.numel() == rows and scales.dtype == torch.float32
    actual, scale = codes.index_select(0, indices).cpu(), scales.reshape(-1).index_select(0, indices).cpu()
    _, expected, expected_scale = truth
    error = relative_l2(actual.float() * scale[:, None], expected.float() * expected_scale[:, None])
    assert torch.isfinite(scale).all().item() and error < 0.01, error
    return {"relative_l2": error, "scale_relative_l2": relative_l2(scale, expected_scale),
            "exact_codes": int((actual == expected).sum()), "elements": actual.numel()}


def grouped_fp16(x, weights, scale, token_scale, groups):
    hidden, = torch_npu.npu_grouped_matmul(
        x=[x], weight=[weights], scale=[scale], per_token_scale=[token_scale],
        group_list=groups, group_list_type=0, split_item=2, group_type=0, output_dtype=torch.float16,
    )
    return hidden


def bench_case(directory, checkpoint, item):
    layer = item["layer"]
    weights, channels_host = read_gate_up(checkpoint, 0, layer)
    (x_host, token_host, groups_host), indices_host, _ = fixture(item["expert_counts"], layer, weights, channels_host)
    x, scale, token, groups, indices = (t.npu() for t in (x_host, channels_host.float(), token_host, groups_host, indices_host))
    torch.npu.config.allow_internal_format = True
    packed = torch_npu.npu_format_cast(weights.npu(), 29)
    torch.npu.config.allow_internal_format = False
    assert torch_npu.get_npu_format(packed) == 29

    def gate():
        return grouped_fp16(x, packed, scale, token, groups)

    hidden = gate()
    truth = activate_reference(hidden.index_select(0, indices).cpu())
    assert hidden.shape == (65536, 768)

    def native(values):
        return torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(values))

    edge_groups = torch.tensor([32], device=hidden.device, dtype=torch.int32)
    neutral_scale = torch.ones((1, 384), device=hidden.device, dtype=torch.float32)
    whole_group = torch.tensor([hidden.shape[0]], device=hidden.device, dtype=torch.int32)

    def fused_raw(values):
        ends = whole_group if values.shape[0] == hidden.shape[0] else edge_groups
        return torch_npu.npu_swiglu_quant(values, smooth_scales=neutral_scale, group_index=ends,
                                         activate_left=True, quant_mode=1, dst_type=torch.int8)

    candidates = {"native": native, "triton_stripes": lambda values: swiglu_fp16_quant(values, tile_rows=16, stripes=True)}
    result = dict(layer=layer, rows=hidden.shape[0], sampled_rows=indices_host.numel(), checks={}, failures={})
    graphs = {}
    # A second input with zero rows and incomplete tiles checks scale and masked stores.
    tail = torch.cat([torch.zeros_like(hidden[:1]), hidden[:31].clone()]).contiguous()
    tail_idx = torch.arange(tail.shape[0], device=hidden.device, dtype=torch.long)
    edge = activate_reference(tail.cpu())
    try:
        q, s = fused_raw(tail)
        probe_codes, probe_scale = q.cpu(), s.reshape(-1).cpu()
        real_rows = edge[2] > 0
        direct_error = relative_l2(probe_scale[real_rows], edge[2][real_rows])
        inverse_error = relative_l2(probe_scale[real_rows].reciprocal(), edge[2][real_rows])
        inverse = inverse_error < direct_error
        zero_codes = bool(probe_codes[0].count_nonzero().item())
        result["native_fused_scale_probe"] = dict(direct_error=direct_error, inverse_error=inverse_error,
                                                  raw_zero_scale=str(probe_scale[0].item()), zero_codes=zero_codes)
        print("FLAGOS_SWIGLU_FUSED_SCALE", layer, result["native_fused_scale_probe"], flush=True)
        if min(direct_error, inverse_error) < 0.01:
            def fused_corrected(values):
                codes, raw = fused_raw(values)
                scale = raw.reshape(-1)
                if inverse:
                    scale = scale.reciprocal()
                scale = torch.where(torch.isfinite(scale), scale, 0)
                if zero_codes:
                    codes = codes * (scale > 0).to(torch.int8)[:, None]
                return codes, scale
            candidates["cann_swiglu_quant"] = fused_corrected
    except (RuntimeError, TypeError, ValueError, AssertionError) as error:
        result["failures"]["cann_swiglu_quant_capability"] = str(error)[-2000:]
        if "5070" in str(error):
            raise
    for name, function in candidates.items():
        print("FLAGOS_SWIGLU_CANDIDATE", layer, name, flush=True)
        try:
            output = function(tail)
            zeros = output[0][0].cpu()
            scales = output[1][0].cpu()
            assert torch.count_nonzero(zeros).item() == 0 and scales.item() == 0, (name, scales.item())
            edge_check = check(output, tail_idx, edge, tail.shape[0])
            graph, out = graph_bench.capture(lambda: function(hidden))
            graph.replay()
            torch.npu.synchronize()
            real_check = check(out, indices, truth, hidden.shape[0])
            result["checks"][name] = dict(real=real_check, edge=edge_check)
            graphs[name] = graph, out
        except (AssertionError, RuntimeError, ValueError, TypeError, CompilationError, MLIRCompilationError) as error:
            if name == "native":
                raise
            result["failures"][name] = str(error)[-2800:] or type(error).__name__
            print("FLAGOS_SWIGLU_REJECTED", layer, name, result["failures"][name], flush=True)
            if "5070" in str(error):
                raise
    samples = graph_bench.interleaved(graphs)
    timings = {name: median(values) for name, values in samples.items()}
    result.update(tail_samples_us=samples, tail_medians_us=timings)
    winner = min(timings, key=timings.get)
    complete = {"native": graph_bench.capture(lambda: native(gate()))}
    if winner != "native":
        complete[winner] = graph_bench.capture(lambda: candidates[winner](gate()))
    full = graph_bench.interleaved(complete)
    for name, (graph, out) in complete.items():
        graph.replay()
        torch.npu.synchronize()
        result["checks"][name]["complete"] = check(out, indices, truth, hidden.shape[0])
    result.update(complete_samples_us=full, complete_medians_us={name: median(values) for name, values in full.items()})
    result["profiles"] = {}
    print("FLAGOS_SWIGLU_TIMING", layer, result["tail_medians_us"], result["complete_medians_us"], flush=True)
    for name, (graph, _) in complete.items():
        result["profiles"][name] = profile(graph, directory / f"layer{layer}-{name}", "PipeUtilization")
    return result


@torch.inference_mode()
def run(output, checkpoint, cases):
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    config = json.loads(cases.read_bytes())
    manifest = sha256((checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest()
    assert manifest == config["checkpoint_index_sha256"]
    graph_bench.CALLS_PER_GRAPH = 3
    graph_bench.ROUNDS = 36
    report = dict(completed=False, rows=65536, input_dtype="fp16", checkpoint_index_sha256=manifest, cases=[])
    for item in config["cases"]:
        report["cases"].append(bench_case(output.parent, checkpoint, item))
        write(output, report)
    report["completed"] = True
    write(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    opts = parser.parse_args()
    run(opts.output, opts.checkpoint, opts.cases)
