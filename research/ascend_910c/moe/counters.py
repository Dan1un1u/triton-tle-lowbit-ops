"""PMU summaries scoped to the measured MoE subgraph. Keep missing values missing."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import argparse
import re
from trace_report import phase, Event, EXCLUDE


# Legacy rtKernelLaunch in these pinned overlays registers blockNum=0 in
# the CANN op table. Recover only the grid verified in launch sources. The
# derived values are per-launched-block averages, not device wall time.
GRID = {
    "flagos_c8_fixpipe_band_0": ("aic", 24),
    "flagos_swiglu_band_div_0": ("aiv", 48),
    "route_scatter_peak_0": ("aiv", 48),
    "route_restore_4_0": ("aiv", 48),
    "_route_parallel_indexed_0": ("aiv", 3),
    "flagos_gate_nz_cube_pipe_0": ("aic", 24),
    "gate_up_epilogue_0": ("aiv", 8),
    "flagos_down_native_512_0": ("aic", 32),
    "_down_tail_0": ("aiv", 8),
    "moe_topk_fast_0": ("aiv", 48),
    "moe_direct_dispatch_0": ("aiv", 48),
    "moe_prefix_counts_0": ("aiv", 48),
    "moe_prefix_match_0": ("aiv", 48),
    "moe_fold_tokens_0": ("aiv", 48),
    "moe_prefix_slots_0": ("aiv", 48),
    "moe_pick_pair_0": ("aiv", 3),
    "moe_pick_one_0": ("aiv", 2),
    "moe_pick_wide_0": ("aiv", 9),
    "moe_gate_stream_0": ("aic", 24),
    **{f"moe_read_gate{k}_0":("aic",24) for k in (2,3,4,6)},
    "moe_gate_act_0": ("aiv", 8),
    "moe_down_stripe160_0": ("aic", 24),
    "moe_dot_vweave_0": ("aic", 8),
    "moe_norm_direct_0": ("aiv", 48),
    "moe_norm_packed_0": ("aiv", 48),
    "moe_qkv_packed_0": ("aiv", 48),
    "moe_decode_rows_512_0": ("aiv", 48),
    **{f"moe_reclaim_{k}_0":("aiv",48) for k in ("front8","front16","back8","back16")},
    "moe_gate_row_0": ("aic", 24),
    "moe_gate_row2_0": ("aic", 24),
    "moe_gate_tile2_0": ("aic", 24),
    **{f"moe_swiglu_{name}_0":("aiv",48) for name in
       ("half16","half32","dense16","dense32","split32","skew32","skew128",
        "skew256","skew512","sep32","deq0","deq1","pairs","shuffle","step")},
}


def from_cycles(data, name, rows):
    if name not in GRID or not all(int(r["Block Num"]) == 0 for r in rows):
        return {}
    kind, count = GRID[name]
    cyc = kind + "_total_cycles"
    tm = ("aicore" if kind == "aic" else "aiv") + "_time(us)"
    # Calibrate cycles/us per block against fully annotated operators
    # on this same trace. Exclude multi-wave launches. For instance 64
    # logical AIV blocks run in two waves on 48 cores. The reported time
    # already includes that factor and gives a spurious half clock if
    # divided by the full logical grid again. Retain direct PMU times.
    freqs = [float(r[cyc])/float(r[tm])/int(r["Block Num"]) for r in data
             if r.get(cyc) not in (None,"N/A","") and 0 < int(r["Block Num"]) <= (24 if kind=="aic" else 48)
             and r["Accelerator Core"] == ("AI_CORE" if kind == "aic" else "AI_VECTOR_CORE")
             and float(r[tm]) > 1.]
    if not freqs or not all(r.get(cyc) not in (None,"N/A","") for r in rows):
        return {}
    mhz = round(median(freqs), 1)
    if not 1799.0 < mhz < 1801.0 or median(abs(f-mhz) for f in freqs)>1.:
        raise ValueError(("unrecognized PMU clock", mhz))
    total = [float(row[cyc])/count/mhz/1000 for row in rows]
    result = {"total_ms": round(sum(total),6)}
    for key in rows[0]:
        if key.startswith(kind + "_") and key.endswith("_ratio"):
            value = sum(float(r[key])*v for r,v in zip(rows,total))
            if value:
                result[key[:-6]+"_ms"] = round(value,6)
    return dict(blocks=count, clock_mhz=mhz, derived_per_block_ms=result)


def stage(row, aliases):
    return phase(Event(0, 0, "", row["Name"], ""), aliases)


def kernel(row):
    return row["Name"].split("__")[0]


def extract(file, aliases):
    data = sorted(csv.DictReader(file.open(encoding="utf-8-sig", newline="")),
                  key=lambda x: float(x["Start Time(us)"].strip()))
    rows = defaultdict(list)
    anchors = [i for i, r in enumerate(data) if stage(r, aliases) == "topk"]
    assert len(anchors) == 48
    for k in anchors:
        lo = next(i for i in range(k, -1, -1) if stage(data[i], aliases) == "post_norm")
        hi = next(i for i in range(k+1, len(data)) if stage(data[i], aliases) == "post_norm"
                  or kernel(data[i]).startswith(("flagos_qkv_vector","moe_qkv_packed")))
        for row in data[lo:hi]:
            if not EXCLUDE.match(kernel(row)):
                rows[kernel(row)].append(row)
    result = {}
    for name, samples in rows.items():
        times = [float(x["Duration(us)"]) for x in samples]
        out = dict(phase=stage(samples[0], aliases), calls=len(samples),
                   sum_ms=sum(times)/1000, median_us=median(times))
        metrics = [k for k in samples[0] if k.startswith(("aic_", "aicore_", "aiv_", "l2_", "hbm_"))]
        counters = {}
        bandwidth = {}
        for key in metrics:
            try:
                xs = [float(r[key]) for r in samples]
            except (ValueError, TypeError):
                continue
            if not any(xs):
                continue
            if key.endswith("_time(us)"):
                counters[key[:-4]+"_ms"] = sum(xs) / 1000
            elif key.endswith("(GB/s)"):
                bandwidth[key] = sum(x*t for x,t in zip(xs,times)) / sum(times)
        if not counters:
            out.update(from_cycles(data, name, samples))
        out["active_time_ms"] = counters or None
        out["weighted_bandwidth"] = bandwidth or None
        result[name] = out
    return result


def aggregate(source):
    pooled = {}
    for name in sorted(set.union(*(set(v) for v in source.values()))):
        items = [d[name] for d in source.values() if name in d]
        per = dict(traces=len(items), phase=items[0]["phase"])
        for k in ("calls", "sum_ms", "median_us"):
            per[k] = round(median(r[k] for r in items), 5)
        for key in ("active_time_ms", "weighted_bandwidth", "derived_per_block_ms"):
            values = [r[key] for r in items if r.get(key)]
            per[key] = ({metric: round(median(r[metric] for r in values if metric in r), 5)
                         for metric in sorted(set().union(*(r.keys() for r in values)))} if values else None)
        pooled[name] = per
    return pooled


def report(root, aliases=()):
    out = {}
    for mode, sub, count in (("prefill", "prefill-traces", 2), ("decode", "traces/optimized", 6)):
        folder = root / sub
        values = {"/".join(p.relative_to(folder).parts[:2]): extract(p, aliases)
                  for p in folder.rglob("kernel_details.csv")}
        assert len(values) == count
        out[mode] = dict(median=aggregate(values), traces=values)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--aliases", type=Path)
    args = parser.parse_args()
    data = report(args.root, json.loads(args.aliases.read_text()) if args.aliases else ())
    args.result.write_text(json.dumps(data, indent=2) + "\n")
