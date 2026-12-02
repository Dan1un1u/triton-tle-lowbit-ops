"""Summarize per-stage Qwen3 MoE GPU activity in SGLang Kineto traces."""

import argparse
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

from qwen3_int8.analyze_decode_profile import GPU_CATEGORIES, RUNTIME_CATEGORIES, end, interval_union_us, trace_events


PREFIX = "flagos/profile/"


def _correlation(event):
    return event.get("args", {}).get("correlation")


def _launch_labels(events, scopes):
    threads = defaultdict(list)
    for scope in scopes:
        threads[(scope.get("pid"), scope.get("tid"))].append((scope["ts"], 0, scope))
    for event in events:
        if event.get("cat") in RUNTIME_CATEGORIES and _correlation(event) is not None:
            threads[(event.get("pid"), event.get("tid"))].append((event["ts"], 1, event))
    labels = {}
    for timeline in threads.values():
        active = []
        for time, is_launch, event in sorted(timeline, key=lambda row: row[:2]):
            if not is_launch:
                heapq.heappush(active, (-time, end(event), event["name"][len(PREFIX):]))
                continue
            while active and active[0][1] <= time:
                heapq.heappop(active)
            if active:
                labels[_correlation(event)] = active[0][2]
    return labels


def _gpu_label(event, labels):
    if event["cat"] != "kernel":
        return "gpu_copy_or_fill"
    name = event["name"].lower()
    if "nccl" in name or "ixccl" in name:
        return "collective"
    if any(key in name for key in ("per_token_quant_int8", "per_token_int8_quant", "scaled_int8_quant")):
        return "int8_dynamic_quant"
    return labels.get(_correlation(event), "unattributed")


def summarize(path):
    events = trace_events(path)
    scopes = [event for event in events if event.get("cat") == "user_annotation"
              and event.get("name", "").startswith(PREFIX)]
    model = [event for event in scopes if event["name"] == PREFIX + "model"]
    if not model:
        raise ValueError(f"{path} contains no annotated Qwen3 forwards")
    launches = _launch_labels(events, scopes)
    gpu = sorted((event for event in events if event.get("cat") in GPU_CATEGORIES), key=lambda event: event["ts"])
    if not gpu:
        raise ValueError(f"{path} contains no GPU activity")
    start, stop = gpu[0]["ts"], max(end(event) for event in gpu)
    groups = defaultdict(list)
    kernel_time = Counter()
    for event in gpu:
        label = _gpu_label(event, launches)
        groups[label].append(event)
        if event["cat"] == "kernel":
            kernel_time[label, event["name"]] += event["dur"] / 1000
    scheduler = sorted((event for event in scopes if event["name"] == PREFIX + "scheduler"),
                       key=lambda event: event["ts"])
    cpu_begin = min(event["ts"] for event in model + scheduler)
    cpu_end = max(end(event) for event in model + scheduler)
    return {
        "trace": path.name,
        "forwards": len(model),
        "gpu_events": len(gpu),
        "gpu_timeline_ms": (stop - start) / 1000,
        "gpu_active_ms": interval_union_us(gpu, start, stop) / 1000,
        "gpu_group_active_ms": {
            label: interval_union_us(activity, start, stop) / 1000 for label, activity in sorted(groups.items())
        },
        "scheduler_cpu_ms": interval_union_us(scheduler, cpu_begin, cpu_end) / 1000,
        "top_kernels": [{"group": group, "kernel": name, "sum_ms": value}
                        for (group, name), value in kernel_time.most_common(18)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", type=Path)
    args = parser.parse_args()
    for trace in args.trace:
        print(json.dumps(summarize(trace), separators=(",", ":")), flush=True)
