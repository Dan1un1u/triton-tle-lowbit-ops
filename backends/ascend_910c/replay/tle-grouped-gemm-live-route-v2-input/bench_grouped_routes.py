"""Measure factoring W8A8 activation scales into native routed expert combination."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl

from bench_gemm import PROJECTION
import bench_gemm_profile as graph_bench


NUM_EXPERTS = 128
TOP_K = 8
K = 384
N = 2048
DIVISOR = 32
CASES = (("decode_1", 1, 32), ("decode_8", 8, 32), ("prefill_1024", 1024, 16),
         ("prefill_8192", 8192, 8))


@triton.jit
def fold_route_weights(routes, assignment_order, row_scale, adjusted,
                       ASSIGNMENTS: tl.constexpr, TILE: tl.constexpr):
    assignment = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = assignment < ASSIGNMENTS
    row = tl.load(assignment_order + assignment, live, other=0)
    scale = tl.load(row_scale + row, live, other=0).to(tl.float32) * 32.0
    route = tl.load(routes + assignment, live, other=0)
    tl.store(adjusted + assignment, route * scale, live)


def fold(routes, assignment_order, row_scale, use_triton):
    if use_triton:
        adjusted = torch.empty_like(routes)
        tile = 256
        fold_route_weights[(triton.cdiv(routes.numel(), tile),)](
            routes, assignment_order, row_scale, adjusted, routes.numel(), tile,
            num_warps=4, multibuffer=False,
        )
        return adjusted
    return routes * (row_scale.index_select(0, assignment_order.flatten()).view_as(routes) * DIVISOR)


def weights(args):
    from safetensors import safe_open

    def load_checkpoint(root, keys):
        files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {}
        for key in keys:
            shards.setdefault(files[key], []).append(key)
        output = {}
        for shard, names in shards.items():
            with safe_open(root / shard, framework="pt", device="cpu") as file:
                for key in names:
                    data = file.get_tensor(key)
                    output[key] = data[:, :K].contiguous() if key.endswith(".weight") else data
        return output

    names = [PROJECTION.replace(".experts.0.", f".experts.{i}.") for i in range(NUM_EXPERTS)]
    tensors = [name + ".weight" for name in names]
    scales = [name + ".weight_scale" for name in names]
    ints = load_checkpoint(args.int8_checkpoint, tensors + scales)
    bf16 = load_checkpoint(args.float_checkpoint, tensors)
    integer = torch.stack([ints[name] for name in tensors])
    channels = torch.stack([ints[name].reshape(N).bfloat16() for name in scales])
    full = torch.stack([bf16[name].bfloat16() for name in tensors])
    assert integer.shape == full.shape == (NUM_EXPERTS, N, K)
    assert integer.dtype == torch.int8 and torch.isfinite(channels).all()
    return integer, channels, full


def route_case(tokens, rng):
    logits = torch.randn((tokens, NUM_EXPERTS), generator=rng)
    logits[:, :8] += 0.6
    chosen, expert_ids = logits.topk(TOP_K, dim=-1)
    routes = chosen.softmax(dim=-1)
    routes[-1, -1] = 0.0
    routes[-1] /= routes[-1].sum()
    flat_ids = expert_ids.flatten()
    group_order = flat_ids.argsort(stable=True)
    assignment_order = group_order.argsort().int()
    counts = flat_ids.bincount(minlength=NUM_EXPERTS)
    marker = torch.arange(tokens, dtype=torch.float32)[:, None].expand(-1, 32).half().contiguous()
    permuted, driver_order = torch_npu.npu_moe_token_permute(
        marker.npu(), expert_ids.int().contiguous().npu(),
    )
    assert torch.equal(driver_order.cpu().flatten(), assignment_order)
    assert torch.equal(permuted.cpu(), marker[group_order // TOP_K])
    return routes.contiguous(), assignment_order, driver_order.flatten(), counts, expert_ids


def reference(x, routes, assignment_order, counts, integer, channels):
    values = x.float()
    scales = values.abs().amax(dim=1) / 127.0
    denominator = torch.where(scales == 0, 1.0, scales)
    codes = (values / denominator[:, None]).round().clamp(-127, 127).to(torch.int8)
    expert_values = torch.empty((values.shape[0], N), dtype=torch.bfloat16)
    offset = 0
    for expert, count in enumerate(counts.tolist()):
        if count:
            a = codes[offset:offset + count]
            w = integer[expert].t().contiguous()
            if count > 16:
                try:
                    acc = torch._int_mm(a, w)
                except RuntimeError:
                    acc = a.int() @ w.int()
            else:
                acc = a.int() @ w.int()
            expert_values[offset:offset + count] = (
                acc.float() * scales[offset:offset + count, None] * channels[expert].float()
            ).bfloat16()
        offset += count
    values = expert_values[assignment_order.long()].view(*routes.shape, N).float()
    return (values * routes[..., None]).sum(dim=1).bfloat16().float(), codes


def relative_l2(output, reference):
    output = output.cpu().float()
    assert output.shape == reference.shape and torch.isfinite(output).all()
    return (output - reference).norm().item() / reference.norm().item()


def measure(output_dir, name, tokens, repeats, rng, host, device):
    int_host, scale_host, _ = host
    integer, channel, full = device
    routes_cpu, order_cpu, order, counts, _ = route_case(tokens, rng)
    routes = routes_cpu.npu()
    groups = counts.npu()
    x_host = torch.randn((tokens * TOP_K, K), generator=rng)
    x_host *= torch.rand((tokens * TOP_K, 1), generator=rng) * 1.8 + 0.2
    x_host[0].zero_()
    x_host = x_host.bfloat16()
    x = x_host.npu()
    a, row = torch_npu.npu_dynamic_quant(x)
    packed_fp16 = channel.float() / DIVISOR
    packed_bf16 = channel / DIVISOR

    try:
        folded = fold(routes, order, row, use_triton=True)
        expected_fold = routes_cpu * (row.cpu()[order_cpu.long()].view_as(routes_cpu) * DIVISOR)
        assert torch.equal(folded.cpu(), expected_fold)
        use_triton = True
        fold_metadata = {"backend": "triton", "relative_l2": 0.0}
    except (RuntimeError, AssertionError, triton.CompilationError) as error:
        use_triton = False
        fold_metadata = {"backend": "torch", "triton_error": str(error).splitlines()[-8:]}
        assert torch.equal(fold(routes, order, row, use_triton).cpu(), expected_fold)

    def gemm(selected_input, weights, output_dtype, *, scale=None, row_scale=None):
        return torch_npu.npu_grouped_matmul(
            x=[selected_input], weight=[weights], scale=[scale] if scale is not None else None,
            per_token_scale=[row_scale] if row_scale is not None else None,
            split_item=2, group_list_type=1, group_type=0, group_list=groups,
            output_dtype=output_dtype,
        )[0]

    def combine(values, probabilities):
        return torch_npu.npu_moe_token_unpermute(
            permuted_tokens=values, sorted_indices=order, probs=probabilities,
        )

    def baseline():
        return combine(gemm(x, full, None), routes)

    def w8a8(codes, token_scale):
        values = gemm(codes, integer, torch.bfloat16, scale=channel, row_scale=token_scale)
        return combine(values, routes)

    def factored(codes, token_scale, intermediate_dtype):
        fp16 = intermediate_dtype == torch.float16
        values = gemm(codes, integer, intermediate_dtype, scale=packed_fp16 if fp16 else packed_bf16)
        adjusted = fold(routes, order, token_scale, use_triton)
        output = combine(values, adjusted)
        return output.bfloat16() if fp16 else output

    def quantized_full(consumer):
        return consumer(*torch_npu.npu_dynamic_quant(x))

    def factor_bf16(codes, token_scale):
        return factored(codes, token_scale, torch.bfloat16)

    def factor_fp16(codes, token_scale):
        return factored(codes, token_scale, torch.float16)

    calls = {
        "cann_bf16": baseline,
        "cann_w8a8_ready": lambda: w8a8(a, row),
        "cann_w8a8_full": lambda: quantized_full(w8a8),
        "factored_bf16_ready": lambda: factor_bf16(a, row),
        "factored_bf16_full": lambda: quantized_full(factor_bf16),
        "factored_fp16_ready": lambda: factor_fp16(a, row),
        "factored_fp16_full": lambda: quantized_full(factor_fp16),
    }
    graph_bench.CALLS_PER_GRAPH = repeats
    graphs = {}
    for arm, call in calls.items():
        print("FLAGOS_GROUP_ROUTE_CAPTURE", name, arm, flush=True)
        graphs[arm] = graph_bench.capture(call)
    expected, pytorch_codes = reference(x_host, routes_cpu, order_cpu, counts, int_host, scale_host)
    npu_codes = a.cpu()
    max_code_difference = int((npu_codes.int() - pytorch_codes.int()).abs().max())
    mismatched_codes = int((npu_codes != pytorch_codes).sum())
    assert max_code_difference <= 1
    del pytorch_codes, npu_codes
    errors = {}
    for arm, (graph, output) in graphs.items():
        graph.replay()
        torch.npu.synchronize()
        assert output.dtype == torch.bfloat16 and output.shape == (tokens, N)
        if arm != "cann_bf16":
            error = relative_l2(output, expected)
            assert error < 0.01, (name, arm, error)
            errors[arm] = error

    replay = {}
    x.mul_(2.0)
    row.mul_(2.0)
    for arm, (graph, output) in graphs.items():
        if arm != "cann_bf16":
            graph.replay()
            torch.npu.synchronize()
            error = relative_l2(output, expected * 2)
            assert error < 0.01, (name, arm, "replay", error)
            replay[arm] = error
    x.mul_(0.5)
    row.mul_(0.5)
    torch.npu.synchronize()

    samples = graph_bench.interleaved(graphs)
    medians = {arm: median(results) for arm, results in samples.items()}
    info = {
        "case": name, "tokens": tokens, "m": tokens * TOP_K, "n": N, "k": K,
        "active_experts": int(counts.count_nonzero()), "expert_counts": counts.tolist(),
        "fold": fold_metadata, "expected_code_differences": mismatched_codes,
        "max_expected_code_difference": max_code_difference,
        "relative_l2": errors, "changed_input_replay_relative_l2": replay,
        "calls_per_graph": repeats, "rounds": graph_bench.ROUNDS, "samples_us": samples,
        "median_us": medians,
        "speedup_vs_cann_bf16": {key: medians["cann_bf16"] / medians[key] for key in errors},
        "profiles": {},
    }
    print("FLAGOS_GROUP_ROUTE_RESULT", name, medians, errors, flush=True)
    for arm in ("cann_bf16", "cann_w8a8_full", "factored_bf16_full", "factored_fp16_full"):
        if tokens >= 8:
            try:
                info["profiles"][arm] = graph_bench.profile(output_dir / f"{name}-{arm}", graphs[arm][0])
            except (RuntimeError, AssertionError, ValueError) as error:
                info["profiles"][arm] = {"error": str(error)}
    return info


@torch.inference_mode()
def run(args):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(20261130)
    host = weights(args)
    integer, scale, bf16 = host
    device = (integer.transpose(1, 2).contiguous().npu(), scale.contiguous().npu(),
              bf16.transpose(1, 2).contiguous().npu())
    report = {
        "device": torch.npu.get_device_name(0), "cann": "9.0.0", "projection": PROJECTION,
        "num_experts": NUM_EXPERTS, "top_k": TOP_K, "tp_local": 2, "weight_format": "ND",
        "weight_scale_divisor": DIVISOR, "routing": "seeded top-k assignments, native permute map",
        "includes_dispatch": False, "includes_combine": True, "includes_tp_reduce": False,
        "floating_baseline": "original BF16 checkpoint and native grouped matmul + weighted unpermute",
        "full_boundary": "BF16 activation ready through BF16 output combined, including dynamic quantization",
        "ready_boundary": "INT8 codes and row scales ready through BF16 output combined",
        "reference": "PyTorch CPU INT8 row-wise max/127 quantization, INT32 dots, grouped BF16 downgrade and FP32 weighted merge",
        "cases": [],
    }
    for name, tokens, repeats in CASES:
        report["cases"].append(measure(args.output.parent, name, tokens, repeats, rng, host, device))
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int8-checkpoint", type=Path, required=True)
    parser.add_argument("--float-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
