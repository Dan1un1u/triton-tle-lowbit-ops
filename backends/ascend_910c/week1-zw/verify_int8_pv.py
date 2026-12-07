"""Check the standalone 910C attention paths with a page-local PyTorch reference."""
import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
import torch_npu
import triton
import quant_attention.attention_ascend as ascend
from quant_attention.attention import low_bit_paged_attention
from quant_attention.benchmark import packed_heads
from quant_attention.cache import quantize_token_heads, view_reserved_kv_page, write_paged_kv
from quant_attention.reference import attention_reference, relative_l2
from quant_attention.tensors import QuantizedRows


M, N, HEADS, KV_HEADS, DIM, PAGE = 8192, 32768, 16, 2, 128, 128
TAIL = 256
DEV = "npu:0"
SEED = 20261128
QK_SCALE = DIM ** -0.5 * math.log2(math.e)


def inputs(use_real):
    if use_real:
        state = torch.load("/fixtures/rank0-layer2.pt", map_location="cpu", weights_only=True)
        assert state["queries"] == M and state["context"] == N and state["rank"] == 0
        q, k, v = (
            state[name].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
            for name in ("query", "key", "value")
        )
        return q, k, v, state["table"].to(DEV, torch.int32), int(state["pool"])
    rng = torch.Generator().manual_seed(SEED)
    q, k, v = (
        torch.randn(shape, generator=rng).to(DEV, torch.float16)
        for shape in ((1, HEADS, M, DIM), (1, KV_HEADS, N, DIM), (1, KV_HEADS, N, DIM))
    )
    pages = N // PAGE
    table = torch.randperm(pages, generator=rng).view(1, pages).to(DEV, torch.int32)
    return q, k, v, table, pages


def gather_cache(cache, slots):
    codes = cache.codes.flatten(0, 1).index_select(0, slots)
    steps = cache.scales.flatten(0, 1).index_select(0, slots)
    return QuantizedRows(codes.transpose(0, 1).unsqueeze(0).contiguous(),
                         steps.transpose(0, 1).unsqueeze(0).contiguous(), DIM, 8)


def query_rows(quantized, start=0):
    return QuantizedRows(quantized.codes[start:].transpose(0, 1).unsqueeze(0).contiguous(),
                         quantized.scales[start:].transpose(0, 1).unsqueeze(0).contiguous(), DIM, 8)


def page_reference(q, k, v, start, mode, head_steps):
    """Round P at the page anchor, then merge page numerators in a stable Softmax."""
    assert mode in ("rowwise_int8", "headwise_int8", "headwise_fp16")
    count = q.codes.shape[2]
    output = torch.empty((HEADS, count, DIM), dtype=torch.float16)
    keys = torch.arange(N)
    for group in range(KV_HEADS):
        kt = k.codes[0, group].float().T.contiguous()
        ks = k.scales[0, group]
        values = v.codes[0, group].reshape(-1, PAGE, DIM).float()
        v_steps = v.scales[0, group].reshape(-1, PAGE)
        if head_steps is not None:
            torch.testing.assert_close(v_steps, head_steps[group].expand_as(v_steps), rtol=0.0, atol=0.0)
        for head in range(group * (HEADS // KV_HEADS), (group + 1) * (HEADS // KV_HEADS)):
            for lo in range(0, count, 256):
                hi = min(lo + 256, count)
                qscale = q.scales[0, head, lo:hi] * QK_SCALE
                logits = q.codes[0, head, lo:hi].float() @ kt
                logits.mul_(qscale[:, None] * ks)
                positions = torch.arange(lo + start + N - M, hi + start + N - M)
                logits.masked_fill_(keys > positions[:, None], -torch.inf)
                logits = logits.view(hi - lo, -1, PAGE)
                anchor = logits.amax(-1)
                safe = torch.where(anchor.isfinite(), anchor, 0.0)
                weights = torch.exp2(logits - safe[..., None])
                rebase = torch.exp2(anchor - anchor.amax(-1, keepdim=True))
                denominator = (weights.sum(-1) * rebase).sum(-1)
                if mode == "rowwise_int8":
                    weighted = weights * v_steps
                    step = weighted.amax(-1) / 255.0
                    p = (weighted / step.clamp_min(1.0e-30)[..., None] + 0.5).floor().clamp_(0, 255)
                    factor = rebase * step
                    output_scale = 1.0
                elif mode == "headwise_int8":
                    p = (weights * 127.0 + 0.5).floor().clamp_(0, 127)
                    factor = rebase
                    output_scale = head_steps[group] / 127.0
                else:
                    p = weights.half().float()
                    factor = rebase
                    output_scale = head_steps[group]
                products = torch.bmm(p.transpose(0, 1).contiguous(), values)
                numerator = (products * factor.T[..., None]).sum(0)
                output[head, lo:hi] = numerator * (output_scale / denominator[:, None])
            if count == M:
                print("reference head", head + 1, "of", HEADS, mode, flush=True)
    return output


def check(actual, expected):
    assert actual.shape == expected.shape
    assert actual.isfinite().all() and expected.isfinite().all()
    l2 = float(relative_l2(actual, expected))
    by_head = [
        float(relative_l2(got, ref))
        for got, ref in zip(actual.unbind(0), expected.unbind(0), strict=True)
    ]
    return {"relative_l2": l2, "max_head_relative_l2": max(by_head), "passes_1pct": 0 <= l2 < .01}


def publish(path, report):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def benchmark_case(report, path, name, data, mode, *, full=False, probability_rows=64):
    q_fp, k_fp, v_fp, table, pages = data
    uses_head = mode != "rowwise_int8"
    pv_int8 = mode != "headwise_fp16"
    head_steps = (v_fp.abs().amax(dim=(0, 2, 3)) / 127.0).float().contiguous() if uses_head else None
    position = torch.arange(N, device=DEV)
    slots = (table[:, position // PAGE].long() * PAGE + position % PAGE).reshape(-1)
    lengths = torch.full((1,), N, device=DEV, dtype=torch.int32)
    offsets = torch.tensor([0, M], device=DEV, dtype=torch.int32)
    native = torch.zeros((2, pages, PAGE, KV_HEADS, DIM), device=DEV, dtype=torch.float16)
    kc, vc = (view_reserved_kv_page(t, 8) for t in native)
    write_paged_kv(packed_heads(k_fp), packed_heads(v_fp), slots, kc, vc, value_head_scales=head_steps)
    q = quantize_token_heads(packed_heads(q_fp), bits=8)
    out = torch.empty((M, HEADS, DIM), dtype=torch.float16, device=DEV)
    calls = []
    original = ascend.npu_paged_prefill

    def observed(*args, **kwargs):
        kwargs["probability_rows"] = probability_rows
        calls.append({
            "kernel": "token_prefill",
            "pv_int8": kwargs["pv_int8"],
            "headwise": kwargs["value_head_scales"] is not None,
            "log2": kwargs["log2"],
            "running_max": kwargs["running_max"],
            "paired_pv": kwargs["paired_pv"],
            "carry_pv": kwargs["carry_pv"],
            "probability_rows": probability_rows,
        })
        return original(*args, **kwargs)

    def candidate():
        return low_bit_paged_attention(q, kc, vc, table, lengths, offsets,
                                       max_query_len=M, max_seq_len=N, pv_int8=pv_int8,
                                       value_head_scales=head_steps, out=out,
                                       block_queries=64, block_keys=128)

    ascend.npu_paged_prefill = observed
    try:
        candidate()
        torch.npu.synchronize()
        assert len(calls) == 1 and calls[0]["headwise"] == uses_head and calls[0]["pv_int8"] == pv_int8
        actual = out.cpu().transpose(0, 1).contiguous()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            candidate()
        torch.npu.synchronize()
        assert len(calls) == 2
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(out.cpu().transpose(0, 1), actual)
        replay_ms = []
        for _ in range(5):
            start = perf_counter()
            graph.replay()
            torch.npu.synchronize()
            replay_ms.append((perf_counter() - start) * 1000)
    finally:
        ascend.npu_paged_prefill = original

    k_ref, v_ref = gather_cache(kc, slots), gather_cache(vc, slots)
    q_tail = query_rows(q, M - TAIL)
    legacy = attention_reference(q_tail, k_ref, v_ref, causal=True, query_start=N - TAIL,
                                 pv_int8=pv_int8, output_dtype=torch.float32).cpu().squeeze(0)
    q_cpu, k_cpu, v_cpu = (
        QuantizedRows(r.codes.cpu(), r.scales.cpu(), r.width, r.bits)
        for r in (query_rows(q), k_ref, v_ref)
    )
    steps_cpu = head_steps.cpu() if head_steps is not None else None
    start = M - TAIL
    tail_binding = QuantizedRows(q_cpu.codes[:, :, start:].contiguous(),
                                 q_cpu.scales[:, :, start:].contiguous(), DIM, 8)
    matched = page_reference(tail_binding, k_cpu, v_cpu, start, mode, steps_cpu)
    row = {
        "case": name, "mode": mode, "dispatch": calls[0],
        "packed_probability_words": mode == "headwise_int8",
        "head_steps": steps_cpu.tolist() if steps_cpu is not None else None,
        "tail_query_count": TAIL,
        "old_tail": check(actual[:, start:], legacy),
        "same_contract_tail": check(actual[:, start:], matched),
        "graph_exactly_equals_warm_output": True,
        "synchronized_graph_samples_ms": replay_ms,
    }
    if mode == "rowwise_int8":
        legacy128 = attention_reference(q_tail, k_ref, v_ref, causal=True, query_start=N - TAIL,
                                        pv_int8=True, block_keys=128, output_dtype=torch.float32)
        row["reference_128key_unsigned_tail"] = check(actual[:, start:], legacy128.cpu().squeeze(0))
    report["cases"][name] = row
    publish(path, report)
    print("tail", name, json.dumps(row), flush=True)
    assert row["same_contract_tail"]["passes_1pct"], (name, row["same_contract_tail"])
    if full:
        before = perf_counter()
        whole = page_reference(q_cpu, k_cpu, v_cpu, 0, mode, steps_cpu)
        row["same_contract_full"] = check(actual, whole)
        row["full_query_count"] = M
        row["pytorch_cpu_seconds"] = perf_counter() - before
        publish(path, report)
        print("full", name, json.dumps(row["same_contract_full"]), flush=True)
        assert row["same_contract_full"]["passes_1pct"], (name, row["same_contract_full"])
    return actual


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-ab", action="store_true", help="run 64/32 rows on one real FP16 PV input")
    args = parser.parse_args()
    filename = "rows-graph-recheck.json" if args.rows_ab else "pv-contract-recheck.json"
    path = Path("/result") / filename
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.npu.set_device(DEV)
    assert torch.npu.get_device_name(DEV) == "Ascend910_9382"
    report = {
        "completed": False,
        "pr_revision": "1ac605a43ebb45a3f08c288d4fd824023cd78dfe",
        "kernel_revision": "e81c7955c1dac4d8b2b8198fe3554ff1cb598ded",
        "kernel_tag": "qwen3-30b-910c-baseline-20261202",
        "hardware": torch.npu.get_device_name(DEV),
        "input_dtype": "torch.float16",
        "ascend_visible_devices": os.environ.get("ASCEND_VISIBLE_DEVICES"),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__, "triton": triton.__version__,
        "synthetic_seed": SEED,
        "real_fixture": "qk-prefill-real-tail-capture/fixtures/rank0-layer2.pt",
        "queries": M, "total_kv": N, "heads": HEADS, "kv_heads": KV_HEADS, "dim": DIM,
        "block_queries": 64, "page_size": PAGE, "cases": {},
    }
    print("runtime", json.dumps(report), flush=True)
    publish(path, report)
    if args.rows_ab:
        real = inputs(use_real=True)
        rows64 = benchmark_case(report, path, "C_real_64", real, "headwise_fp16")
        rows32 = benchmark_case(report, path, "C_real_32", real, "headwise_fp16", probability_rows=32)
        report["rows_outputs_equal"] = torch.equal(rows64, rows32)
        assert report["rows_outputs_equal"]
    else:
        synthetic = inputs(use_real=False)
        benchmark_case(report, path, "B_synthetic", synthetic, "headwise_int8", full=True)
        benchmark_case(report, path, "A_synthetic", synthetic, "rowwise_int8")
        benchmark_case(report, path, "C_synthetic", synthetic, "headwise_fp16")
        benchmark_case(report, path, "B_real_layer2_rank0", inputs(use_real=True), "headwise_int8", full=True)
    report["completed"] = True
    publish(path, report)


if __name__ == "__main__":
    main()
