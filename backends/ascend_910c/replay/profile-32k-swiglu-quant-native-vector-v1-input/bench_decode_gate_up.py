"""Probe three ways to shorten the measured 8-row MoE gate/up stage."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from collections import defaultdict

import torch
import torch_npu
from safetensors import safe_open
from vllm_ascend.utils import enable_custom_op

import bench_gemm_profile as graph_bench
from decode_gate_up import EXPERTS, INPUT, ROWS, WIDTH, active_rows, cann_dot, epilogue, triton_dot


def read_gate_up(path, rank, layer=0):
    keys = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    wanted = {}
    for expert in range(EXPERTS):
        prefix = f"model.layers.{layer}.mlp.experts.{expert}"
        for projection in ("gate_proj", "up_proj"):
            for suffix in ("weight", "weight_scale"):
                key = f"{prefix}.{projection}.{suffix}"
                wanted.setdefault(keys[key], []).append(key)
    result = {}
    begin, end = rank * WIDTH, (rank + 1) * WIDTH
    for file_name, names in wanted.items():
        with safe_open(path / file_name, framework="pt", device="cpu") as handle:
            for name in names:
                result[name] = handle.get_tensor(name)[begin:end].contiguous()
    weights, scales = [], []
    for expert in range(EXPERTS):
        prefix = f"model.layers.{layer}.mlp.experts.{expert}"
        weights.append(torch.cat([result[f"{prefix}.{p}.weight"] for p in ("gate_proj", "up_proj")]).T.contiguous())
        scales.append(torch.cat([result[f"{prefix}.{p}.weight_scale"].view(WIDTH) for p in ("gate_proj", "up_proj")]))
    return torch.stack(weights), torch.stack(scales).bfloat16().float()


def fixture(generator, expert_ids, weights, channel_scales):
    src = (torch.randn((1, INPUT), generator=generator) * 2.0).bfloat16().float()
    quant_scale = src.abs().amax(dim=-1) / 127.0
    x = (src / quant_scale[:, None]).round().clamp(-127, 127).to(torch.int8).expand(ROWS, -1).contiguous()
    scales = quant_scale.repeat(ROWS)
    counts = torch.bincount(expert_ids, minlength=EXPERTS)
    prefix = torch.cumsum(counts, 0)
    reference = [x[row:row+1].int() @ weights[expert].int() for row, expert in enumerate(expert_ids.tolist())]
    acc = torch.cat(reference)
    floats = acc.float() * scales[:, None] * channel_scales[expert_ids]
    gate, up = floats.chunk(2, -1)
    value = torch.nn.functional.silu(gate) * up
    scale = value.abs().amax(dim=1) / 127.0
    q = (value / torch.where(scale == 0, 1.0, scale)[:, None]).round().clamp(-127, 127).to(torch.int8)
    return (x, scales, prefix), (acc, q, scale)


def check(label, result, truth, stock):
    _, want_q, want_s = truth
    q, s = [entry.cpu() for entry in result[:2]]
    q0, s0 = stock
    actual = q.float() * s[:, None]
    want = want_q.float() * want_s[:, None]
    scaled = q0.float() * s0[:, None]
    error = ((actual - want).norm() / want.norm()).item()
    against_cann = ((actual - scaled).norm() / scaled.norm()).item()
    assert error < 0.01, (label, "independent PyTorch", error)
    return {"relative_l2": error, "vs_cann_relative_l2": against_cann,
            "codes_equal_to_pytorch": int(q.eq(want_q).sum()), "codes_equal_to_cann": int(q.eq(q0).sum()),
            "num_codes": q.numel(), "max_scale_diff": (s - want_s).abs().max().item()}


def timed_trace(root, graph):
    api = torch_npu.profiler
    conf = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1, data_simplification=False)
    with api.profile(
        activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
        schedule=api.schedule(wait=0, warmup=0, active=2, repeat=1),
        on_trace_ready=api.tensorboard_trace_handler(str(root)),
        experimental_config=conf,
    ) as profile:
        for _ in range(2):
            graph.replay()
            torch.npu.synchronize()
            profile.step()
    path, = root.rglob("kernel_details.csv")
    parts = defaultdict(float)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            parts[row["Name"]] += float(row["Duration(us)"]) / (2 * graph_bench.CALLS_PER_GRAPH)
    return {"csv": str(path.relative_to(root.parent)), "sha256": sha256(path.read_bytes()).hexdigest(),
            "phases_us": dict(parts)}


def write(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert enable_custom_op()
    weights, channels = read_gate_up(args.checkpoint, 0)
    torch.npu.config.allow_internal_format = True
    w_nd = weights.npu()
    w_nz = torch_npu.npu_format_cast(w_nd, 29)
    assert torch_npu.get_npu_format(w_nz) == 29
    w_nz_list = [torch_npu.npu_format_cast(w, 29) for w in w_nd.unbind(0)]
    assert all(torch_npu.get_npu_format(w) == 29 for w in w_nz_list)
    torch.npu.config.allow_internal_format = False
    channel = channels.npu()
    channel_list = list(channel.unbind(0))
    generator = torch.Generator().manual_seed(20261130)
    expert_sets = (torch.tensor([0, 5, 16, 43, 64, 88, 99, 127]),
                   torch.tensor([1, 7, 15, 22, 29, 31, 35, 48]), torch.arange(120, 128))
    fixtures = [fixture(generator, ids, weights, channels) for ids in expert_sets]
    x, scale, prefix = [value.npu() for value in fixtures[0][0]]

    def stock():
        return torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz(
            x=x, weight=w_nz, weight_scale=channel, x_scale=scale, group_list=prefix, bias=None, swiglu_limit=0,
        )

    def stock_list():
        return torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz_tensor_list(
            x=x, weight=w_nz_list, weight_scale=channel_list, x_scale=scale, group_list=prefix, bias=None, swiglu_limit=0,
        )

    def vendor_raw(layout, sparse):
        return cann_dot(x, layout, active_rows(prefix) if sparse else prefix, 2 if sparse else 0)

    raw_calls = {
        "cann_nz_int32": lambda: vendor_raw(w_nz, False),
        "cann_sparse_nd_int32": lambda: vendor_raw(w_nd, True),
        "cann_nd_int32": lambda: vendor_raw(w_nd, False),
        "tle_nz_n128": lambda: triton_dot(x, w_nz, prefix, 128, 128),
        "tle_nz_n256": lambda: triton_dot(x, w_nz, prefix, 256, 128),
    }
    calls = {"cann_fused": stock, "cann_tensor_list": stock_list}
    graphs = {}
    report = {"shape": [ROWS, INPUT, 2 * WIDTH], "experts": EXPERTS, "reference_expert_sets": [a.tolist() for a in expert_sets],
              "failures": {}, "raw_exact": {}, "checks": {}, "profiles": {},
              "checkpoint_index_sha256": sha256((args.checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest()}
    for arm, function in raw_calls.items():
        try:
            acc = function()
            assert acc.dtype == torch.int32
            assert torch.equal(acc.cpu(), fixtures[0][1][0]), (arm, "raw accumulator mismatch")
            report["raw_exact"][arm] = True
            calls[arm] = lambda function=function: epilogue(function(), prefix, scale, channel)
        except Exception as issue:
            report["failures"][arm] = str(issue).splitlines()[-20:]
            print("FLAGOS_DECODE_GATE_RAW_FAILURE", arm, report["failures"][arm], flush=True)
        write(args.output, report)
    graph_bench.CALLS_PER_GRAPH = 48
    graph_bench.ROUNDS = 48
    expected_cann = [[entry.cpu() for entry in stock()[:2]]]
    for arm, function in calls.items():
        print("FLAGOS_DECODE_GATE_CAPTURE", arm, flush=True)
        try:
            eager = function()
            check(arm, eager, fixtures[0][1], expected_cann[0])
            graphs[arm] = graph_bench.capture(function)
        except Exception as issue:
            if arm == "cann_fused":
                raise
            report["failures"][arm] = str(issue).splitlines()[-18:]
            print("FLAGOS_DECODE_GATE_CAPTURE_FAILURE", arm, report["failures"][arm], flush=True)
        write(args.output, report)
    for case, ((next_x, next_scale, next_prefix), truth) in enumerate(fixtures + fixtures[:1]):
        x.copy_(next_x)
        scale.copy_(next_scale)
        prefix.copy_(next_prefix)
        entry = {}
        for arm, (graph, output) in graphs.items():
            graph.replay()
            torch.npu.synchronize()
            if arm == "cann_fused":
                cann_output = [piece.cpu() for piece in output[:2]]
            entry[arm] = check(arm, output, truth, cann_output)
        report["checks"][case] = entry
    times = graph_bench.interleaved(graphs)
    report["samples"] = times
    report["median_us"] = {arm: median(values) for arm, values in times.items()}
    report["timing_completed"] = True
    write(args.output, report)
    print("FLAGOS_DECODE_GATE_TIMING", report["median_us"], flush=True)
    for arm, (graph, _) in graphs.items():
        try:
            report["profiles"][arm] = timed_trace(args.output.parent / arm, graph)
        except (RuntimeError, ValueError) as issue:
            report["profiles"][arm] = {"error": str(issue).splitlines()[-12:]}
        write(args.output, report)
    report["completed"] = True
    write(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    run(parser.parse_args())
