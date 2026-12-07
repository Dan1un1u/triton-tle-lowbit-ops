"""Week2 experiment one: probability_rows on the C config with real inputs.

Week 1 swept probability_rows on torch.randn and reported the wrong direction.
This repeats it on the captured layer-2 tensors, the real page table and the
real per-head V scales, with the C configuration (headwise V scale + FP16 PV),
and records both the full attention latency and the Vector time that generates
P, so the two can be told apart.

The same run closes the week-1 caveat that the accuracy numbers only held on
synthetic data: the L2 here is against the same-precision, same-implementation
PyTorch reference, with reference Q/K/V gathered back out of the cache.

Reference errors use the legacy generic contract. Run verify_int8_pv.py for
the same-contract numerical gate.
"""
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

import quant_attention.attention_ascend as ASCEND
from functools import partial
from quant_attention.attention import low_bit_paged_attention
from quant_attention.benchmark import packed_heads, time_pair
from quant_attention.cache import quantize_token_heads, view_reserved_kv_page, write_paged_kv
from quant_attention.reference import attention_reference, relative_l2
from quant_attention.tensors import QuantizedRows

FIXTURE = Path("/result/week2/rank0-layer2.pt")
OUT = Path("/result/week2/real-rows-sweep.json")
PROFILE_DIR = Path("/result/week2/trace-rows")
REPLAY_INPUT = "/workspace/backends/ascend_910c/replay/c8-paged-int8-pv-replay-v11/input"

DEV = "npu"
BATCH, HEADS, KV_HEADS = 1, 16, 2
QUERIES, KEYS, DIM = 8192, 32768, 128
PAGE, BITS = 128, 8
POOL = 768
CHECK_ROWS = 256
WARMUP, REPEATS = 10, 30
ROWS = (128, 96, 48)

data = torch.load(FIXTURE, map_location="cpu", weights_only=True)
assert data["queries"] == QUERIES and data["context"] == KEYS, (data["queries"], data["context"])

q_fp = data["query"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
k_fp = data["key"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
v_fp = data["value"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
table = data["table"].to(DEV, torch.int32)
stored_scales = data["value_head_scales"].float().tolist()
production = data["full_output"].to(DEV).float()

pos = torch.arange(KEYS, device=DEV)
slots = (table[:, pos // PAGE].long() * PAGE + pos % PAGE).reshape(-1)
lengths = torch.full((BATCH,), KEYS, device=DEV, dtype=torch.int32)
offsets = torch.arange(BATCH + 1, device=DEV, dtype=torch.int32) * QUERIES
q_vendor = packed_heads(q_fp)
prepared_q = quantize_token_heads(q_vendor, bits=BITS)
page_shape = (POOL, PAGE, KV_HEADS, DIM)

# One fixed scale per KV head, self-consistent with the data the kernel reads.
scale_h = (v_fp.abs().amax(dim=(0, 2, 3)) / 127.0).float().contiguous()


def fp16_cache(source):
    cache = torch.zeros(page_shape, dtype=source.dtype, device=source.device)
    cache.flatten(0, 1).index_copy_(0, slots, packed_heads(source))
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
    flat_codes = cache.codes.reshape(POOL * PAGE, KV_HEADS, DIM)
    flat_scales = cache.scales.reshape(POOL * PAGE, KV_HEADS)
    codes = flat_codes[slots].reshape(BATCH, KEYS, KV_HEADS, DIM).permute(0, 2, 1, 3).contiguous()
    scales = flat_scales[slots].reshape(BATCH, KEYS, KV_HEADS).permute(0, 2, 1).contiguous()
    return QuantizedRows(codes, scales, DIM, BITS)


q_ref_codes = prepared_q.codes.reshape(BATCH, QUERIES, HEADS, DIM).permute(0, 2, 1, 3).contiguous()
q_ref_scales = prepared_q.scales.reshape(BATCH, QUERIES, HEADS).permute(0, 2, 1).contiguous()
start = QUERIES - CHECK_ROWS
q_tail = QuantizedRows(q_ref_codes[:, :, start:].contiguous(),
                       q_ref_scales[:, :, start:].contiguous(), DIM, BITS)

try:
    sys.path.insert(0, REPLAY_INPUT)
    from profile_shared_attention_core import profile_graph
except Exception as exc:  # noqa: BLE001
    profile_graph = None
    PROFILE_ERROR = repr(exc)[:200]
else:
    PROFILE_ERROR = None

report = {
    "fixture": str(FIXTURE), "layer": data["layer"], "rank": data["rank"],
    "check_rows": CHECK_ROWS, "scale_per_head_derived": scale_h.tolist(),
    "scale_per_head_stored": stored_scales, "profile_error": PROFILE_ERROR, "rows": {},
}

ORIG_PREFILL = ASCEND.npu_paged_prefill

for rows in ROWS:
    # low_bit_paged_attention does not forward probability_rows; inject it the
    # same way week 1's ab_rows.py did. 64 is the default when log2 is off.
    ASCEND.npu_paged_prefill = (ORIG_PREFILL if rows == 64
                                else partial(ORIG_PREFILL, probability_rows=rows))
    native = torch.zeros((2, *page_shape), device=DEV, dtype=torch.float16)
    kc, vc = (view_reserved_kv_page(p, BITS) for p in native)
    write_paged_kv(packed_heads(k_fp), packed_heads(v_fp), slots, kc, vc,
                   value_head_scales=scale_h)
    out = torch.empty((BATCH * QUERIES, HEADS, DIM), dtype=torch.float16, device=DEV)

    def candidate(kc=kc, vc=vc, out=out, rows=rows):
        return low_bit_paged_attention(prepared_q, kc, vc, table, lengths, offsets,
                                       max_query_len=QUERIES, max_seq_len=KEYS,
                                       pv_int8=False, value_head_scales=scale_h, out=out,
                                       block_queries=64, block_keys=128)

    entry = {"probability_rows": rows, "is_default": rows == 64}
    try:
        got = candidate()
        torch.npu.synchronize()
        k_ref, v_ref = rows_from_cache(kc), rows_from_cache(vc)
        entry["v_scale_is_constant_per_head"] = bool(
            (v_ref.scales.amax(dim=2) - v_ref.scales.amin(dim=2)).abs().max().item() == 0.0)
        expected = attention_reference(q_tail, k_ref, v_ref, causal=True,
                                       query_start=KEYS - QUERIES + start, pv_int8=False,
                                       output_dtype=torch.float32)
        mine = got.reshape(BATCH, QUERIES, HEADS, DIM).permute(0, 2, 1, 3)[:, :, start:].float()
        entry["relative_l2"] = float(relative_l2(mine, expected))
        entry["passes_1_percent"] = entry["relative_l2"] < 0.01
        # Indicative only: production ran a different implementation and quantizer.
        shaped = got.reshape(QUERIES, HEADS, DIM).float()
        entry["relative_l2_vs_production"] = float(relative_l2(shaped, production))
        del k_ref, v_ref, expected, mine, shaped
        torch.npu.empty_cache()
        entry["median_ms"] = time_pair(torch.npu, baseline, candidate, WARMUP, REPEATS)
        if profile_graph is not None:
            traces = profile_graph(candidate, PROFILE_DIR / f"rows{rows}", "PipeUtilization")
            pipes = {}
            for trace in traces:
                for name, info in trace["kernels"].items():
                    if "token_prefill" in name:
                        pipes[name] = {"count": info["count"], "counters": info["median_counters"]}
            entry["pipe"] = pipes
    except Exception as exc:  # noqa: BLE001
        entry["error"] = repr(exc)[:400]
    report["rows"][str(rows)] = entry
    print("rows", rows, json.dumps(entry), flush=True)
    del native, kc, vc, out
    torch.npu.empty_cache()

ASCEND.npu_paged_prefill = ORIG_PREFILL
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
