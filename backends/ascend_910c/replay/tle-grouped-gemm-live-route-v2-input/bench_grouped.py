"""Measure grouped Qwen expert down projections with the deployment quantization ABI."""
import argparse
from itertools import accumulate
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from bench_gemm import K, N, PROJECTION, checkpoint_tensor
from bench_gemm_profile import CALLS_PER_GRAPH, ROUNDS, capture, interleaved, profile


TP = 2
LOCAL_K = K // TP
CASES = {
    "decode_8": (1,) * 8,
    "decode_64": (0, 1, 2, 5) * 8,
    "prefill_8192": (256, 384, 640, 768) * 4,
}


def expert_weights(args, count):
    integer, scales, full = [], [], []
    for index in range(count):
        path = PROJECTION.replace("experts.0.", f"experts.{index}.")
        quant = checkpoint_tensor(args.int8_checkpoint, path + ".weight")
        scale = checkpoint_tensor(args.int8_checkpoint, path + ".weight_scale")
        value = checkpoint_tensor(args.float_checkpoint, path + ".weight")
        assert quant.shape == value.shape == (N, K) and quant.dtype == torch.int8
        assert scale.numel() == N
        integer.append(quant[:, :LOCAL_K].contiguous())
        full.append(value[:, :LOCAL_K].to(torch.bfloat16).contiguous())
        scales.append(scale.reshape(N).to(torch.bfloat16))
    return torch.stack(integer), torch.stack(scales), torch.stack(full)


def reference(a, sa, weights, scales, counts):
    a, sa = a.cpu(), sa.float().cpu()
    results = []
    for expert, (start, end) in enumerate(zip((0, *accumulate(counts)), accumulate(counts))):
        if start == end:
            continue
        left = a[start:end].contiguous()
        right = weights[expert].t().contiguous()
        if end - start > 16:
            try:
                result = torch._int_mm(left, right)
            except RuntimeError:
                result = left.int() @ right.int()
        else:
            result = left.int() @ right.int()
        results.append((result.float() * sa[start:end, None] * scales[expert].float()).bfloat16())
    return torch.cat(results).float()


def measure(path, case, counts, gen, weights):
    count = len(counts)
    wq, sw, bf = (tensor[:count] for tensor in weights)
    w = wq.transpose(1, 2).contiguous().npu()
    wf = bf.transpose(1, 2).contiguous().npu()
    scale = sw.contiguous().npu()
    rows = sum(counts)
    x = torch.randn((rows, LOCAL_K), generator=gen).to(torch.bfloat16).npu()
    groups = torch.tensor(counts, dtype=torch.int64, device=x.device)
    a, sa = torch_npu.npu_dynamic_quant(x)

    def bf16():
        return torch_npu.npu_grouped_matmul(x=[x], weight=[wf], split_item=2, group_type=0,
                                           group_list_type=1, group_list=groups)[0]

    def quantized(codes, row_scale):
        return torch_npu.npu_grouped_matmul(
            x=[codes], weight=[w], scale=[scale], per_token_scale=[row_scale], split_item=2,
            group_type=0, group_list_type=1, group_list=groups, output_dtype=torch.bfloat16,
        )[0]

    calls = {"bf16": bf16,
             "w8a8_ready": lambda: quantized(a, sa),
             "w8a8_complete": lambda: quantized(*torch_npu.npu_dynamic_quant(x))}
    graphs = {}
    for name, call in calls.items():
        print("FLAGOS_GMM_CAPTURE", case, name, flush=True)
        graphs[name] = capture(call)
    expected = reference(a, sa, wq, sw, counts)
    denom = expected.norm().item()
    errors = {}
    for name, (graph, dest) in graphs.items():
        graph.replay()
        torch.npu.synchronize()
        assert dest.shape == (rows, N) and dest.dtype == torch.bfloat16
        if not name.startswith("w8a8"):
            continue
        error = (dest.cpu().float() - expected).norm().item() / denom
        assert error < 0.01, (case, name, error)
        errors[name] = error
    assert torch.equal(graphs["w8a8_ready"][1], graphs["w8a8_complete"][1])
    samples = interleaved(graphs)
    medians = {name: median(values) for name, values in samples.items()}
    result = dict(case=case, m=rows, n=N, k=LOCAL_K, num_experts=count, counts=counts,
                  median_us=medians, same_precision_relative_l2=errors, samples_us=samples)
    result["speedup"] = {name: medians["bf16"] / medians[name] for name in errors}
    result["profiles"] = {name: profile(path / (case + "-" + name), graph)
                          for name, (graph, _) in graphs.items()}
    return result


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(20261130)
    prepared = expert_weights(args, max(map(len, CASES.values())))
    report = {"device": torch.npu.get_device_name(0), "projection": PROJECTION,
              "tp_shape": TP, "weight_format": "ND", "routing": "seeded activations, synthetic expert counts",
              "precision": "BF16 group baseline and W8A8 group output BF16",
              "includes_dispatch": False, "includes_combine": False,
              "calls_per_replay": CALLS_PER_GRAPH, "graph_rounds": ROUNDS, "cases": []}
    for case, counts in CASES.items():
        result = measure(args.output.parent, case, counts, gen, prepared)
        report["cases"].append(result)
        print("FLAGOS_GMM_RESULT", case, result["median_us"], result["speedup"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8-checkpoint", type=Path, required=True)
    parser.add_argument("--float-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
