"""Compare the fused prefill gate/up with a materialized INT32 split on 910C."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch_npu
from triton.compiler.errors import MLIRCompilationError
from vllm_ascend.utils import enable_custom_op

import bench_gemm_profile as graph_bench
from bench_decode_gate_up import read_gate_up
from decode_gate_up import EXPERTS, INPUT, WIDTH, cann_dot


ROWS = 8192 * 8
ROUNDS = 32
REPEATS = 4
PROFILE_RUNS = 3


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def fixture(counts, layer, weights, channels):
    gen = torch.Generator().manual_seed(20261130 + layer)
    x = torch.randint(-127, 128, (ROWS, INPUT), dtype=torch.int8, generator=gen)
    token_scale = (0.004 + 0.021 * torch.rand((ROWS,), generator=gen)).contiguous()
    x[0].zero_()
    token_scale[0] = 0.0
    assert len(counts) == EXPERTS and sum(counts) == ROWS and min(counts) >= 0
    prefix = torch.tensor(counts, dtype=torch.int64).cumsum(0)
    ends = prefix.tolist()
    active = sorted((i for i, n in enumerate(counts) if n > 0), key=lambda i: counts[i], reverse=True)
    rows = {0, ROWS - 1}
    for expert in set(active[:8] + active[-4:]):
        rows.update((ends[expert] - counts[expert], ends[expert] - 1))
    sampled = sorted(rows)
    accumulators, qref, sref = [], [], []
    for row in sampled:
        expert = bisect_right(ends, row)
        acc = x[row:row + 1].int() @ weights[expert].int()
        gate, up = (acc.float() * token_scale[row] * channels[expert]).chunk(2, dim=-1)
        values = torch.nn.functional.silu(gate) * up
        out_scale = values.abs().amax(dim=1) / 127.0
        divisor = torch.where(out_scale > 0.0, out_scale, 1.0)
        code = (values / divisor[:, None]).round().clamp(-127, 127).to(torch.int8)
        accumulators.append(acc)
        qref.append(code)
        sref.append(out_scale)
    result = tuple(torch.cat(values) for values in (accumulators, qref, sref))
    return (x, token_scale, prefix), torch.tensor(sampled, dtype=torch.int64), result


def relative_l2(actual, expected):
    return (actual - expected).norm().item() / max(expected.norm().item(), 1e-12)


def check(result, indices, truth):
    q, s = result[:2]
    assert q.shape == (ROWS, WIDTH) and q.dtype == torch.int8
    assert s.numel() == ROWS and s.dtype == torch.float32
    q = q.index_select(0, indices).cpu()
    s = s.view(-1).index_select(0, indices).cpu()
    _, ref_q, ref_s = truth
    error = relative_l2(q.float() * s[:, None], ref_q.float() * ref_s[:, None])
    assert torch.isfinite(s).all().item() and q[0].count_nonzero().item() == 0 and s[0].item() == 0.0
    assert error < 0.01, error
    return {"relative_l2": error, "scales_relative_l2": relative_l2(s, ref_s),
            "code_matches": int((q == ref_q).sum()), "elements": q.numel()}


def profile(graph, path, metric):
    api = torch_npu.profiler
    config = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level2,
                                     aic_metrics=getattr(api.AiCMetrics, metric), data_simplification=False)
    with api.profile(activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
                     on_trace_ready=api.tensorboard_trace_handler(str(path)),
                     experimental_config=config) as recorder:
        for _ in range(PROFILE_RUNS):
            graph.replay()
            torch.npu.synchronize()
            recorder.step()
    csv_file, = path.rglob("kernel_details.csv")
    values = defaultdict(lambda: defaultdict(list))
    with csv_file.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            op = values[row["Name"]]
            op["Duration(us)"].append(float(row["Duration(us)"]))
            for key, value in row.items():
                if key.startswith(("aic_", "aiv_")):
                    try:
                        op[key].append(float(value))
                    except (TypeError, ValueError):
                        continue
    assert values
    return {"csv": str(csv_file.relative_to(path.parent.parent)), "sha256": digest(csv_file),
            "op_medians": {name: {field: median(samples) for field, samples in fields.items() if samples}
                           for name, fields in values.items()}}


def benchmark_case(output_dir, item, checkpoint):
    weights, channels = read_gate_up(checkpoint, 0, item["layer"])
    (x_cpu, token_scale, prefix), sampled, truth = fixture(item["expert_counts"], item["layer"],
                                                          weights, channels)
    x, scales, groups, channel_scales, indices = (t.npu() for t in (x_cpu, token_scale, prefix, channels, sampled))
    torch.npu.config.allow_internal_format = True
    nz = torch_npu.npu_format_cast(weights.npu(), 29)
    assert torch_npu.get_npu_format(nz) == 29
    torch.npu.config.allow_internal_format = False

    def stock():
        return torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz(
            x=x, weight=nz, weight_scale=channel_scales, x_scale=scales, group_list=groups,
            bias=None, swiglu_limit=0,
        )

    def dot():
        return cann_dot(x, nz, groups, 0)

    counts = torch.tensor(item["expert_counts"], dtype=torch.int64).npu()

    def native_tail(acc):
        return torch.ops._C_ascend.npu_dequant_swiglu_quant(
            x=acc, weight_scale=channel_scales, activation_scale=scales, bias=None,
            quant_scale=None, quant_offset=None, group_index=counts, activate_left=True, quant_mode=1)

    result = dict(layer=item["layer"], chunk=item["chunk"], expert_counts=item["expert_counts"],
                  sampled_rows=sampled.tolist(), checks={}, errors={}, profiles={})
    functions = {"cann_fused": stock}
    try:
        raw = dot()
        assert raw.shape == (ROWS, 2 * WIDTH) and raw.is_contiguous() and raw.dtype == torch.int32
        assert raw.index_select(0, indices).cpu().equal(truth[0])
        functions.update(cann_int32_materialized=dot,
                         cann_tail_ready=lambda: native_tail(raw),
                         split_complete_cann_tail=lambda: native_tail(dot()))
    except (AssertionError, MLIRCompilationError, RuntimeError, ValueError) as error:
        result["errors"]["materialized"] = str(error)[-3000:]

    graphs = {}
    for arm, run in functions.items():
        try:
            graph, dst = graph_bench.capture(run)
            graph.replay()
            torch.npu.synchronize()
            if arm != "cann_int32_materialized":
                result["checks"][arm] = check(dst, indices, truth)
            graphs[arm] = graph, dst
            print("FLAGOS_GEMM_ARM_VALID", item["layer"], arm, flush=True)
        except (AssertionError, MLIRCompilationError, RuntimeError, ValueError) as error:
            if arm == "cann_fused":
                raise
            result["errors"][arm] = str(error)[-3000:]
    write(output_dir / f"timing-layer{item['layer']}.json", result)
    names = list(graphs)
    samples = {name: [] for name in names}
    torch.npu.synchronize()
    for repeat in range(ROUNDS):
        start_arm = repeat % len(names)
        for name in names[start_arm:] + names[:start_arm]:
            t0 = perf_counter_ns()
            graphs[name][0].replay()
            torch.npu.synchronize()
            samples[name].append((perf_counter_ns() - t0) / (1000 * REPEATS))
    result["timing"] = "synchronized host wall clock divided by calls per graph"
    result["samples_us"] = samples
    result["median_us"] = {name: median(times) for name, times in samples.items()}
    print("FLAGOS_GEMM_32K_SAMPLES", item["layer"], result["median_us"], flush=True)
    write(output_dir / f"timing-layer{item['layer']}.json", result)
    variants = ("cann_fused", "cann_int32_materialized", "split_complete_cann_tail")
    for name in (variant for variant in variants if variant in graphs):
        for metric in ("PipeUtilization", "MemoryAccess"):
            key = f"{name}-{metric}"
            try:
                result["profiles"][key] = profile(graphs[name][0], output_dir / f"layer{item['layer']}" / key, metric)
            except (AssertionError, OSError, RuntimeError, ValueError) as error:
                result["errors"][key] = str(error)[-3000:]
    return result


@torch.inference_mode()
def main(output, checkpoint, cases):
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert enable_custom_op()
    graph_bench.CALLS_PER_GRAPH = REPEATS
    graph_bench.ROUNDS = ROUNDS
    plan = json.loads(cases.read_bytes())
    manifest = checkpoint / "model.safetensors.index.json"
    assert digest(manifest) == plan["checkpoint_index_sha256"]
    report = dict(completed=False, shape=[ROWS, INPUT, 2 * WIDTH], device=torch.npu.get_device_name(0),
                  boundary="routed INT8 and scales to quantized SwiGLU output",
                  activations="seeded INT8 and FP32 token scales", expert_counts="archived 32K request",
                  checkpoint_index_sha256=digest(manifest), rounds=ROUNDS, calls_per_replay=REPEATS, cases=[])
    for case in plan["cases"]:
        report["cases"].append(benchmark_case(output.parent, case, checkpoint))
        write(output, report)
    report["completed"] = True
    write(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.checkpoint, args.cases)
