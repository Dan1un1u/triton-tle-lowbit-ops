"""Cube MAC cost ratio, INT8 vs FP16, at 128x128x128.

N distinct input tiles per launch, so the loop cannot be folded away and the
load traffic lands on aic_mte2 rather than the aic_mac counter we read.
"""
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

sys.path.insert(0, "/workspace/backends/ascend_910c/replay/"
                   "c8-paged-int8-pv-replay-v11/input")
from profile_shared_attention_core import profile_graph

N = 32
OUT = Path("/result/week1/mac-rate.json")


@triton.jit
def k8(a, b, o, N: tl.constexpr):
    r = tl.arange(0, 128)
    c = tl.arange(0, 128)
    acc = tl.zeros((128, 128), dtype=tl.int32)
    for i in range(N):
        x = tl.load(a + i * 16384 + r[:, None] * 128 + c[None, :])
        y = tl.load(b + i * 16384 + r[:, None] * 128 + c[None, :])
        acc += tl.dot(x, y, out_dtype=tl.int32)
    tl.store(o + r[:, None] * 128 + c[None, :], acc)


@triton.jit
def k16(a, b, o, N: tl.constexpr):
    r = tl.arange(0, 128)
    c = tl.arange(0, 128)
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for i in range(N):
        x = tl.load(a + i * 16384 + r[:, None] * 128 + c[None, :])
        y = tl.load(b + i * 16384 + r[:, None] * 128 + c[None, :])
        acc += tl.dot(x, y, out_dtype=tl.float32)
    tl.store(o + r[:, None] * 128 + c[None, :], acc)


g = torch.Generator().manual_seed(7)
a8 = torch.randint(-127, 128, (N, 128, 128), generator=g, dtype=torch.int8).npu()
b8 = torch.randint(-127, 128, (N, 128, 128), generator=g, dtype=torch.int8).npu()
a6 = a8.to(torch.float16)
b6 = b8.to(torch.float16)
o8 = torch.empty((128, 128), dtype=torch.int32, device="npu")
o6 = torch.empty((128, 128), dtype=torch.float32, device="npu")

KEEP = ("Duration(us)", "aic_mac_time(us)", "aic_mte1_time(us)",
        "aic_mte2_time(us)", "aic_fixpipe_time(us)")
report = {"dots_per_launch": N, "cases": {}}
for name, fn in (("int8", lambda: k8[(1,)](a8, b8, o8, N, num_warps=4, multibuffer=False)),
                 ("fp16", lambda: k16[(1,)](a6, b6, o6, N, num_warps=4, multibuffer=False))):
    try:
        traces = profile_graph(fn, Path("/result/week1/trace-mac") / name, "PipeUtilization")
        rows = {n: {k: v for k, v in i["median_counters"].items() if k in KEEP}
                for t in traces for n, i in t["kernels"].items()}
        report["cases"][name] = rows
    except Exception as exc:  # noqa: BLE001
        report["cases"][name] = {"error": repr(exc)[:400]}
    print(name, json.dumps(report["cases"][name]), flush=True)

ok = {n: c for n, c in report["cases"].items() if "error" not in c}
if len(ok) == 2:
    def mac(rows):
        return sum(c.get("aic_mac_time(us)", 0.0) for c in rows.values())
    m8, m16 = mac(ok["int8"]), mac(ok["fp16"])
    report["mac_int8_us"] = m8
    report["mac_fp16_us"] = m16
    report["r_fp16_over_int8"] = m16 / m8 if m8 else None
OUT.write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1))
