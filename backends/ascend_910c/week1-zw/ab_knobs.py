"""Week1: Vector 侧三个旋钮的计时消融。

注意: headwise 配置用的是合成的 value_head_scales, 不是真实标定值,
所以 B/C/D 的输出数值不可信, 只有计时有意义。
"""
import argparse, json
from pathlib import Path
import torch, torch_npu
import quant_attention.attention as QA
from quant_attention.benchmark import make_attention_case, time_pair

ORIG = QA.low_bit_paged_attention
OUT = Path("/result/week1/ab-knobs.json")

a = argparse.Namespace(
    device="npu", operator="attention", bits=8, batch=1, heads=16,
    kv_heads=2, queries=8192, keys=32768, dim=128, rows=256, paged=True,
    include_kv_update=False, page_size=128, block_queries=64, block_keys=128,
    keys_per_split=None, ungrouped_decode=False, fp16_pv=False,
    reuse_value_sums=False, stage_active_kv=False, log2=False,
    log2_tiled=False, nr64=False, full_reference=False,
    warmup=10, repeats=30, cuda_graph=False, require_task_ratio=False)

CASES = [("A_base", False, True, False), ("B_headwise", True, True, False),
         ("C_fp16pv", True, False, False), ("D_log2", True, True, True)]


def wrap(headwise, pv_int8, log2):
    def inner(q, k, v, *args, **kw):
        if headwise:
            kw["value_head_scales"] = torch.full(
                (a.kv_heads,), 0.02, dtype=torch.float32, device=q.codes.device)
        kw["pv_int8"] = pv_int8
        kw["log2"] = log2
        return ORIG(q, k, v, *args, **kw)
    return inner


r = {"note": "headwise cases use synthetic V head scales; timing only", "cases": {}}
for name, hw, pv, lg in CASES:
    QA.low_bit_paged_attention = wrap(hw, pv, lg)
    try:
        p, base, cand, _ = make_attention_case(a, torch.Generator().manual_seed(20261128))
        cand()
        torch.npu.synchronize()
        t = time_pair(torch.npu, base, cand, a.warmup, a.repeats)
        r["cases"][name] = {"headwise": hw, "pv_int8": pv, "log2": lg, "median_ms": t}
    except Exception as e:
        r["cases"][name] = {"headwise": hw, "pv_int8": pv, "log2": lg, "error": repr(e)[:300]}
    print(name, r["cases"][name], flush=True)
QA.low_bit_paged_attention = ORIG

ok = {k: v for k, v in r["cases"].items() if "median_ms" in v}
if "A_base" in ok:
    for k, v in ok.items():
        v["vs_A"] = v["median_ms"]["low_bit"] / ok["A_base"]["median_ms"]["low_bit"]
if "B_headwise" in ok:
    for k, v in ok.items():
        v["vs_B"] = v["median_ms"]["low_bit"] / ok["B_headwise"]["median_ms"]["low_bit"]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(r, indent=2))
print(json.dumps(r, indent=2))
