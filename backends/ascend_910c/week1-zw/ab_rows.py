import argparse, json
from functools import partial
from pathlib import Path
import torch, torch_npu
import quant_attention.attention_ascend as A
from quant_attention.benchmark import make_attention_case, time_pair
from quant_attention.reference import relative_l2

a = argparse.Namespace(device="npu", operator="attention", bits=8, batch=1, heads=16,
    kv_heads=2, queries=8192, keys=32768, dim=128, rows=256, paged=True,
    include_kv_update=False, page_size=128, block_queries=64, block_keys=128,
    keys_per_split=None, ungrouped_decode=False, fp16_pv=False, reuse_value_sums=False,
    stage_active_kv=False, log2=False, log2_tiled=False, nr64=False, full_reference=True,
    warmup=10, repeats=30, cuda_graph=False, require_task_ratio=False)

p, base, cand, checks = make_attention_case(a, torch.Generator().manual_seed(20261128))
orig = A.npu_paged_prefill
r = {"baseline": p, "checks": checks, "variants": {}}
out = {}
for name, rows in (("rows64", None), ("rows32", 32)):
    A.npu_paged_prefill = orig if rows is None else partial(orig, probability_rows=rows)
    out[name] = cand().clone()
    torch.npu.synchronize()
    r["variants"][name] = time_pair(torch.npu, base, cand, a.warmup, a.repeats)
    print(name, r["variants"][name], flush=True)
A.npu_paged_prefill = orig
r["rows32_over_rows64"] = r["variants"]["rows32"]["low_bit"] / r["variants"]["rows64"]["low_bit"]
r["rows32_vs_rows64_l2"] = float(relative_l2(out["rows32"], out["rows64"]))
destination = Path('/result/week1/ab-rows.json')
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(r, indent=2), encoding='utf-8')
print(json.dumps(r, indent=2))
