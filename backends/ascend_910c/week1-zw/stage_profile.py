"""Week1 task2: 按硬件 pipe 拆 token_prefill 融合 kernel 的分段 profile。"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, "/repo/backends/ascend_910c/replay/c8-paged-int8-pv-replay-v11/input")

import torch, torch_npu
from profile_shared_attention_core import profile_graph
from quant_attention.benchmark import make_attention_case

STAGES = {
    "pack_query": "读页 / Q 打包",
    "sum_value_page": "读页 / V 页求和",
    "token_prefill": "融合主体 (QK+Softmax+P重量化+PV+Cube/Vector交接)",
    "finish_contiguous": "归一化写回",
}

def label(name):
    for key, text in STAGES.items():
        if key in name:
            return text
    return "厂商/其他"

def case_args(queries, keys):
    return argparse.Namespace(
        device="npu", operator="attention", bits=8, batch=1, heads=16, kv_heads=2,
        queries=queries, keys=keys, dim=128, rows=256, paged=True, include_kv_update=False,
        page_size=128, block_queries=64, block_keys=128, keys_per_split=None,
        ungrouped_decode=False, fp16_pv=False, reuse_value_sums=False, stage_active_kv=False,
        log2=False, log2_tiled=False, nr64=False, full_reference=False,
        warmup=10, repeats=30, cuda_graph=False, require_task_ratio=False,
    )

def flatten(traces):
    rows = {}
    for trace in traces:
        for name, info in trace["kernels"].items():
            counters = info["median_counters"]
            duration = counters.get("Duration(us)")
            rows[name] = {
                "stage": label(name),
                "count": info["count"],
                "median_us": duration,
                "total_us": None if duration is None else duration * info["count"],
                "pipe": {k: v for k, v in counters.items() if k.startswith(("aic_", "aiv_"))},
            }
    return rows

def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/repo/.week1-results/prefill-stage-profile.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    args = case_args(8192, 32768)
    rng = torch.Generator().manual_seed(20261128)
    provider, baseline, candidate, checks = make_attention_case(args, rng)
    report = {
        "shape": {"queries": args.queries, "keys": args.keys, "heads": args.heads,
                  "kv_heads": args.kv_heads, "dim": args.dim},
        "chip": torch.npu.get_device_name(),
        "baseline_provider": provider,
        "checks": checks,
        "profiles": {},
    }
    for which, graph in (("low_bit", candidate), ("fp16_baseline", baseline)):
        report["profiles"][which] = {}
        for metric in ("PipeUtilization", "MemoryAccess"):
            try:
                traces = profile_graph(graph, out.parent / "trace" / which / metric, metric)
                report["profiles"][which][metric] = flatten(traces)
            except Exception as error:
                report["profiles"][which][metric] = {"error": repr(error)}
            print("STAGE_PROFILE", which, metric, flush=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["profiles"]["low_bit"].get("PipeUtilization", {}),
                     ensure_ascii=False, indent=2))

main()
