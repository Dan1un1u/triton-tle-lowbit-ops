"""Week1: headwise + FP16 PV with self-consistent per-head V scales.

The paged V cache is written with one fixed scale per KV head. The writer stores
that same scale on every code row, so the PyTorch reference reads exactly the
numbers the kernel reads. The L2 check therefore stays same-precision and
same-implementation; nothing in quant_attention is modified.

Reference Q/K/V are gathered back out of the cache, so the comparison cannot
drift from the kernel's inputs through a re-implemented quantizer.

Reference errors use the legacy generic contract. Run verify_int8_pv.py for
the same-contract numerical gate.
"""
import json
import math
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from quant_attention.attention import low_bit_paged_attention
from quant_attention.benchmark import packed_heads, time_pair
from quant_attention.cache import quantize_token_heads, view_reserved_kv_page, write_paged_kv
from quant_attention.reference import attention_reference, relative_l2
from quant_attention.tensors import QuantizedRows

OUT = Path("/result/week1/qk-pv-split.json")
DEV = "npu"
BATCH, HEADS, KV_HEADS = 1, 16, 2
QUERIES, KEYS, DIM = 8192, 32768, 128
PAGE, BITS = 128, 8
CHECK_ROWS = 256          # trailing queries compared against the reference
WARMUP, REPEATS = 10, 30

rng = torch.Generator().manual_seed(20261128)
q_fp = torch.randn((BATCH, HEADS, QUERIES, DIM), generator=rng).to(DEV, torch.float16)
k_fp = torch.randn((BATCH, KV_HEADS, KEYS, DIM), generator=rng).to(DEV, torch.float16)
v_fp = torch.randn((BATCH, KV_HEADS, KEYS, DIM), generator=rng).to(DEV, torch.float16)

blocks = math.ceil(KEYS / PAGE)
pages = BATCH * blocks
table = torch.randperm(pages, generator=rng).reshape(BATCH, blocks).to(DEV, torch.int32)
pos = torch.arange(KEYS, device=DEV)
slots = (table[:, pos // PAGE].long() * PAGE + pos % PAGE).reshape(-1)
lengths = torch.full((BATCH,), KEYS, device=DEV, dtype=torch.int32)
offsets = torch.arange(BATCH + 1, device=DEV, dtype=torch.int32) * QUERIES
q_vendor = packed_heads(q_fp)
prepared_q = quantize_token_heads(q_vendor, bits=BITS)
page_shape = (pages, PAGE, KV_HEADS, DIM)

# One fixed scale per KV head, derived from the data the benchmark actually uses.
scale_h = (v_fp.abs().amax(dim=(0, 2, 3)) / 127.0).float().contiguous()

# CANN FP16 paged baseline, identical to benchmark.make_paged_candidate.
def fp16_cache(data):
    cache = torch.zeros(page_shape, dtype=data.dtype, device=data.device)
    cache.flatten(0, 1).index_copy_(0, slots, packed_heads(data))
    return cache

k_pages, v_pages = fp16_cache(k_fp), fp16_cache(v_fp)
k_vendor, v_vendor = k_pages.flatten(2), v_pages.flatten(2)
mask = torch.ones((2048, 2048), device=DEV, dtype=torch.bool).triu(1)

def baseline():
    return torch_npu.npu_fused_infer_attention_score(
        q_vendor, k_vendor, v_vendor, block_table=table, block_size=PAGE, input_layout="TND",
        atten_mask=mask, num_heads=HEADS, num_key_value_heads=KV_HEADS, scale=DIM ** -0.5,
        actual_seq_lengths=[QUERIES], actual_seq_lengths_kv=[KEYS], sparse_mode=3,
    )[0]


def rows_from_cache(cache):
    """Gather (tokens, heads, dim) cache rows into reference layout."""
    flat_codes = cache.codes.reshape(pages * PAGE, KV_HEADS, DIM)
    flat_scales = cache.scales.reshape(pages * PAGE, KV_HEADS)
    codes = flat_codes[slots].reshape(BATCH, KEYS, KV_HEADS, DIM).permute(0, 2, 1, 3).contiguous()
    scales = flat_scales[slots].reshape(BATCH, KEYS, KV_HEADS).permute(0, 2, 1).contiguous()
    return QuantizedRows(codes, scales, DIM, BITS)


q_ref_codes = prepared_q.codes.reshape(BATCH, QUERIES, HEADS, DIM).permute(0, 2, 1, 3).contiguous()
q_ref_scales = prepared_q.scales.reshape(BATCH, QUERIES, HEADS).permute(0, 2, 1).contiguous()
start = QUERIES - CHECK_ROWS
q_tail = QuantizedRows(q_ref_codes[:, :, start:].contiguous(),
                       q_ref_scales[:, :, start:].contiguous(), DIM, BITS)

# name, headwise, pv_int8, running_max, paired_pv, carry_pv
CASES = [
    ("B_headwise_int8pv", True, True, False, False, False),
    ("C_headwise_fp16pv", True, False, False, False, False),
]

report = {"check_rows": CHECK_ROWS, "scale_per_head": scale_h.tolist(), "cases": {}}
for name, headwise, pv_int8, run_max, paired, carry in CASES:
    native = torch.zeros((2, *page_shape), device=DEV, dtype=torch.float16)
    kc, vc = (view_reserved_kv_page(p, BITS) for p in native)
    head_scales = scale_h if headwise else None
    write_paged_kv(packed_heads(k_fp), packed_heads(v_fp), slots, kc, vc,
                   value_head_scales=head_scales)
    out = torch.empty((BATCH * QUERIES, HEADS, DIM), dtype=torch.float16, device=DEV)

    def candidate(kc=kc, vc=vc, out=out, head_scales=head_scales, pv_int8=pv_int8,
                  run_max=run_max, paired=paired, carry=carry):
        return low_bit_paged_attention(prepared_q, kc, vc, table, lengths, offsets,
                                       max_query_len=QUERIES, max_seq_len=KEYS,
                                       pv_int8=pv_int8, value_head_scales=head_scales, out=out,
                                       block_queries=64, block_keys=128,
                                       running_max=run_max, paired_pv=paired, carry_pv=carry)

    entry = {"headwise": headwise, "pv_int8": pv_int8, "running_max": run_max,
             "paired_pv": paired, "carry_pv": carry}
    try:
        got = candidate()
        torch.npu.synchronize()
        k_ref, v_ref = rows_from_cache(kc), rows_from_cache(vc)
        entry["v_scale_is_constant_per_head"] = bool(
            (v_ref.scales.amax(dim=2) - v_ref.scales.amin(dim=2)).abs().max().item() == 0.0)
        expected = attention_reference(q_tail, k_ref, v_ref, causal=True,
                                       query_start=KEYS - QUERIES + start, pv_int8=pv_int8,
                                       output_dtype=torch.float32)
        mine = got.reshape(BATCH, QUERIES, HEADS, DIM).permute(0, 2, 1, 3)[:, :, start:].float()
        entry["relative_l2"] = float(relative_l2(mine, expected))
        entry["passes_1_percent"] = entry["relative_l2"] < 0.01
        del k_ref, v_ref, expected, mine
        torch.npu.empty_cache()
        entry["median_ms"] = time_pair(torch.npu, baseline, candidate, WARMUP, REPEATS)
        import sys
        sys.path.insert(0, "/workspace/backends/ascend_910c/replay/"
                           "c8-paged-int8-pv-replay-v11/input")
        from profile_shared_attention_core import profile_graph
        traces = profile_graph(candidate, OUT.parent / "trace-ladder" / name, "PipeUtilization")
        entry["pipe"] = {n: {"count": i["count"], "counters": i["median_counters"]}
                         for t in traces for n, i in t["kernels"].items()}
    except Exception as exc:  # noqa: BLE001
        entry["error"] = repr(exc)[:400]
    report["cases"][name] = entry
    print(name, json.dumps(entry), flush=True)
    del native, kc, vc, out
    torch.npu.empty_cache()

ok = {k: v for k, v in report["cases"].items() if "median_ms" in v}
if "A_base_rowwise" in ok:
    base = ok["A_base_rowwise"]["median_ms"]["low_bit"]
    for v in ok.values():
        v["vs_A"] = v["median_ms"]["low_bit"] / base
        v["vs_cann_fp16"] = v["median_ms"]["low_bit"] / v["median_ms"]["fp16"]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
