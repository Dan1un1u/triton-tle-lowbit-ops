"""Check BF16 boundaries and benchmark norm/quant tails on rank-local decode rows."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
from safetensors import safe_open
from vllm_ascend.utils import enable_custom_op

import bench_gemm_profile as graph_bench
from bench_decode_down import trace
from decode_projection import (EPS, WIDTH, cann_add_norm_quant, fast_add_norm_quant,
                               fast_quant, stock_add_norm_quant)


LAYERS = tuple(range(0, 48, 2))
ROUNDS = 48


def load_weights(model, mapping):
    keys = defaultdict(list)
    for layer in LAYERS:
        name = f"model.layers.{layer}.input_layernorm.weight"
        keys[mapping[name]].append((layer, name))
    weights = {}
    for filename, entries in keys.items():
        with safe_open(model / filename, framework="pt", device="cpu") as source:
            for layer, name in entries:
                weights[layer] = source.get_tensor(name)
                assert weights[layer].dtype == torch.bfloat16 and weights[layer].shape == (WIDTH,)
    return weights


def reference_quant(x):
    values = x.float()
    scale = values.abs().amax(dim=-1) / 127.0
    divisor = torch.where(scale == 0, 1.0, scale)
    q = (values / divisor.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def reference_add(x, res, gamma):
    updated = (x.float() + res.float()).bfloat16()
    values = updated.float()
    inv_rms = torch.rsqrt(values.square().mean(-1, keepdim=True) + EPS)
    norm_before_weight = (values * inv_rms).bfloat16()
    norm = (norm_before_weight.float() * gamma.float()).bfloat16()
    return (*reference_quant(norm), updated)


def cases(weights):
    rng = torch.Generator().manual_seed(20261130)
    variants = []
    for index, layer in enumerate(LAYERS):
        x = torch.randn((1, WIDTH), generator=rng) * (0.03, 1.0, 3.0)[index % 3]
        y = torch.randn((1, WIDTH), generator=rng) * (0.2, 1.0, 2.0)[index % 3]
        variants.append((f"layer-{layer}", x.bfloat16(), y.bfloat16(), weights[layer]))
    x = variants[3][1]
    zero = torch.zeros_like(x)
    ties = torch.arange(WIDTH).view(1, -1).remainder(254).float() - 126.5
    ties[0, 0] = -127
    ties[0, -1] = 127
    flat = torch.ones_like(x)
    return variants + [
        ("zero", zero, zero, weights[0]),
        ("cancellation", x, -x, weights[2]),
        ("half-integers", ties.bfloat16(), zero, flat.flatten()),
        ("tiny", x * 1e-7, zero, weights[4]),
    ]


def ratio(x, y):
    assert x.shape == y.shape and torch.isfinite(x).all()
    denominator = torch.linalg.vector_norm(y.float())
    error = torch.linalg.vector_norm(x.float() - y.float())
    return float(error / denominator) if denominator else float(error)


def compare(actual, expected):
    actual = tuple(v.cpu() for v in actual)
    q, scale, *updated = actual
    q_ref, scale_ref, *updated_ref = expected
    assert q.dtype == q_ref.dtype and scale.dtype == scale_ref.dtype
    metrics = {
        "quants_exact": int((q == q_ref).sum()),
        "dequant_relative_l2": ratio(q.float() * scale[:, None], q_ref.float() * scale_ref[:, None]),
        "scale_relative_l2": ratio(scale, scale_ref),
        "zeros_match": bool((scale == 0).equal(scale_ref == 0)),
    }
    if updated:
        metrics.update(residual_exact=updated[0].equal(updated_ref[0]),
                       residual_relative_l2=ratio(updated[0], updated_ref[0]))
    return metrics, actual


def capture(function, calls):
    for inputs in calls[:3]:
        function(*inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = [function(*values) for values in calls]
    graph.replay()
    torch.npu.synchronize()
    return graph, outputs


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_and_measure(path, report, case_type, samples, modes):
    normal = case_type == "add_norm"
    device_cases = [tuple(v.npu() for v in ((x, r, g) if normal else (x,))) for _, x, r, g in samples]
    references = [reference_add(x, r, g) if normal else reference_quant(x) for _, x, r, g in samples]
    result = {"checks": {}, "failures": {}, "profiles": {}}
    report[case_type] = result
    graphs = {}
    stock = []
    for name, fn in modes.items():
        try:
            graph, outputs = capture(fn, device_cases)
            checks = []
            for index, (item, target) in enumerate(zip(outputs, references)):
                cmp, actual = compare(item, target)
                cmp["case"] = samples[index][0]
                if name == "stock":
                    stock.append(actual)
                else:
                    native, _ = compare(item, stock[index])
                    cmp["stock_relative_l2"] = native["dequant_relative_l2"]
                    cmp["stock_exact_codes"] = native["quants_exact"]
                checks.append(cmp)
            result["checks"][name] = checks
            graphs[name] = (graph, outputs)
            print("FLAGOS_PROJ_CHECK", case_type, name,
                  max(c["dequant_relative_l2"] for c in checks),
                  sum(c["quants_exact"] for c in checks),
                  max(c.get("stock_relative_l2", 0) for c in checks), flush=True)
        except Exception as exc:
            if name == "stock":
                raise
            result["failures"][name] = str(exc).splitlines()[-14:]
            print("FLAGOS_PROJ_FAILURE", case_type, name, result["failures"][name], flush=True)
        save(path, report)
    graph_bench.CALLS_PER_GRAPH = len(samples)
    graph_bench.ROUNDS = ROUNDS
    result["samples_us"] = graph_bench.interleaved(graphs)
    result["median_us"] = {name: median(values) for name, values in result["samples_us"].items()}
    print("FLAGOS_PROJ_TIMES", case_type, result["median_us"], flush=True)
    save(path, report)
    for name, (graph, _) in graphs.items():
        for metric in ("PipeUtilization", "MemoryAccess"):
            label = f"{case_type}-{name}-{metric}"
            result["profiles"][label] = trace(path.parent / label, graph, metric, len(samples))
            save(path, report)


@torch.inference_mode()
def main(output, model):
    torch.npu.set_device(0)
    assert enable_custom_op()
    manifest = model / "model.safetensors.index.json"
    conf = json.loads((model / "config.json").read_bytes())
    assert conf["num_hidden_layers"] == 48 and conf["hidden_size"] == WIDTH and conf["rms_norm_eps"] == EPS
    weights = load_weights(model, json.loads(manifest.read_bytes())["weight_map"])
    samples = cases(weights)
    report = dict(width=WIDTH, fixture_count=len(samples), eps=EPS, rounds=ROUNDS,
                  checkpoint_index_sha256=sha256(manifest.read_bytes()).hexdigest(), completed=False)
    verify_and_measure(output, report, "add_norm", samples, {
        "stock": stock_add_norm_quant,
        "cann_fused": cann_add_norm_quant,
        "tle_fused": fast_add_norm_quant,
    })
    verify_and_measure(output, report, "quant", samples, {"stock": torch_npu.npu_dynamic_quant, "tle": fast_quant})
    report["completed"] = True
    save(output, report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    main(args.output, args.model)
