"""C8 NPU trace accounting. Keep the two ranks and each measured step separate.

Task durations and exposed intervals have different meanings. Ownership of
overlapped time is a reporting convention, never an estimate of causal speedup.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Event:
    start: int  # nanoseconds (avoid cancellation with epoch timestamps)
    stop: int
    stream: str
    name: str
    shape: str


def load(path):
    def ns(value):
        return int(Decimal(value.strip()) * 1000)

    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            start = ns(row["Start Time(us)"])
            stop = start + ns(row["Duration(us)"])
            if stop < start:
                raise ValueError("negative duration")
            yield Event(start, stop, row["Stream ID"], row["Name"], row["Input Shapes"])


# First match receives the interval for visibility accounting. Cube bands
# therefore take priority over side-stream activation work. AICPU helper tasks
# are outside this partition. HCCL ranges are paired with their device aliases.
RULES = (
    ("AddRmsNormBias|moe_norm_", "post_norm"),
    ("aclnnMatmul_|moe_dot_", "router"),
    ("MoeGatingTopK|moe_topk_|moe_pick_", "topk"),
    ("MoeInitRouting|_route_parallel|aclnnCumsum|moe_prefix_|moe_direct_", "dispatch"),
    ("flagos_c8_fixpipe_band|flagos_gate_nz_cube|moe_gate_stream|moe_read_gate|moe_gate_row|moe_gate_tile", "gate_up"),
    ("grouped_live|flagos_down_native|moe_down_", "down"),
    ("flagos_swiglu_band|moe_swiglu_|gate_up_epilogue|moe_gate_act", "swiglu"),
    ("prepare_and_clear|_plan_clear|moe_fold_|aclnnInplaceZero|route_scatter_peak|shifts|apply_gain", "metadata"),
    ("route_restore|_down_tail|moe_decode_rows_|moe_restore_|moe_reclaim_|_moe_dual_tail", "restore"),
    ("hcom_allReduce|AivKernel|small_put_|small_add_", "tp"),
    ("aclnnCat|moe_join_", "join"),
)
ORDER = tuple(dict.fromkeys(k for _, k in RULES)) + ("other",)
EXCLUDE = re.compile(".*AicpuKernel$|hcom_allGather")


def phase(event, aliases):
    for pat, name in (*aliases, *RULES):
        if re.match(pat, event.name):
            if name not in ORDER:
                raise ValueError(f"unknown group {name}")
            return name
    return "other"


def account(intervals, begin, end):
    pts = {begin, end}
    for a, b, _ in intervals:
        pts.add(a)
        pts.add(b)
    pts = sorted(pts)
    if pts[0] != begin or pts[-1] != end:
        raise ValueError("misbounded event")
    live, visible = Counter(), Counter()
    for x, y in zip(pts, pts[1:]):
        active = {k for a, b, k in intervals if a <= x < b}
        for k in active:
            live[k] += y - x
        owner = next((k for k in ORDER if k in active), "gap")
        visible[owner] += y - x
    assert sum(visible.values()) == end - begin
    return live, visible


def summarize(path, mode, *, layers=48, aliases=()):
    rows = sorted(load(path), key=lambda r: r.start)
    anchor = [i for i, r in enumerate(rows) if phase(r, aliases) == "topk"]
    if len(anchor) != layers:
        raise ValueError(f"need {layers} logical routers, observed {len(anchor)}")
    live, visible, calls, other = Counter(), Counter(), Counter(), Counter()
    segments, prior_end = [], None
    for index in anchor:
        i = next(j for j in range(index, -1, -1) if phase(rows[j], aliases) == "post_norm")
        j = next(j for j in range(index + 1, len(rows))
                 if rows[j].name.startswith(("flagos_qkv_vector","moe_qkv_packed")) or phase(rows[j], aliases) == "post_norm")
        chunk = [r for r in rows[i:j] if not EXCLUDE.match(r.name)]
        if not any(phase(r, aliases) == "tp" for r in chunk):
            raise ValueError("No logical TP reduction")
        if prior_end is not None and rows[i].start < prior_end:
            raise ValueError("overlapping layer scopes")
        if rows[index].name == "MoeGatingTopK":
            tokens = 32768 if mode == "prefill" else 1
            if f"{tokens},128" not in rows[index].shape:
                raise ValueError(f"unexpected routing contract {rows[index].shape}")
        # Count the HCCL range and its identically timed device alias only once.
        begin = rows[i].start
        end = max(r.stop for r in chunk)
        boundary = rows[j].start
        if end > boundary + 2000:
            raise ValueError(f"crossing the next block at layer {len(segments)}")
        intervals = [(r.start, r.stop, phase(r, aliases)) for r in chunk]
        a, b = account(intervals, begin, end)
        live.update(a)
        visible.update(b)
        calls.update(r.name.split("__")[0] for r in chunk)
        other.update(r.name for r in chunk if phase(r, aliases) == "other")
        segments.append((end - begin, max(0, boundary - end)))
        prior_end = end

    result = dict(span_ms=sum(k[0] for k in segments) / 1e6,
                  next_gap_ms=sum(k[1] for k in segments) / 1e6,
                  layers=len(segments), calls=dict(calls), unknown=dict(other))
    for kind, data in (("active_ms", live), ("exposed_ms", visible)):
        result[kind] = {k: v / 1e6 for k, v in sorted(data.items())}
    return result


def aggregate(items):
    def med(data):
        return statistics.median(data)
    result = {k: med([row[k] for row in items]) for k in ("span_ms", "next_gap_ms")}
    for k in ("active_ms", "exposed_ms"):
        names = set().union(*(row[k] for row in items))
        result[k] = {s: med([row[k].get(s, 0) for row in items]) for s in sorted(names)}
    return result


def report(root, aliases=()):
    output = {}
    for mode, parent in (("prefill", "prefill-traces"), ("decode", "traces/optimized")):
        result = {}
        for rank in (0, 1):
            files = sorted((root / parent / f"rank{rank}").glob("**/kernel_details.csv"))
            samples = {p.relative_to(root / parent / f"rank{rank}").parts[0]:
                       summarize(p, mode, aliases=aliases) for p in files}
            expected = {"chunk1"} if mode == "prefill" else {"step9", "step57", "step105"}
            if set(samples) != expected or len(samples) != len(files):
                raise ValueError(f"check trace coverage {mode} {rank} {list(samples)}")
            result[str(rank)] = dict(samples=samples, median=aggregate(list(samples.values())))
        output[mode] = dict(ranks=result, typical_ms=aggregate([d["median"] for d in result.values()]))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace_root", type=Path)
    p.add_argument("--aliases", type=Path, help="JSON array of [regex, phase] extensions")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    aliases = json.loads(args.aliases.read_text()) if args.aliases else ()
    data = report(args.trace_root, aliases)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["typical_ms"] for k, v in data.items()}, indent=2))
