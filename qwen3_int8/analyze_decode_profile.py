"""Measure complete eight-request decode steps from a vLLM Kineto trace."""

import argparse
import bisect
import gzip
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


DECODE_SCOPE = "execute_context_0(0)_generation_8(8)"
GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
RUNTIME_CATEGORIES = {"cuda_runtime", "cuda_driver"}
SCHEDULER_SCOPES = {
    "flagos_scheduler: schedule": "scheduler_schedule_ms",
    "flagos_scheduler: update_from_output": "scheduler_update_ms",
}
GPU_GROUPS = (
    "dynamic_quant_ms", "moe_gemm_ms", "moe_routing_ms", "attention_ms",
    "other_kernels_ms", "gpu_transfers_ms",
)


def trace_events(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        trace = json.load(stream)
    return [event for event in trace["traceEvents"] if event.get("ph") == "X" and "dur" in event]


def end(event):
    return event["ts"] + event["dur"]


def overlap(event, start, stop):
    return max(0, min(stop, end(event)) - max(start, event["ts"]))


def interval_union_us(events, start, stop):
    union = 0
    right = start
    for event in events:
        left = max(start, right, event["ts"])
        event_end = min(stop, end(event))
        if event_end > left:
            union += event_end - left
            right = event_end
    return union


def kernel_group(event):
    if event["cat"] != "kernel":
        return "gpu_transfers_ms"
    name = event["name"].lower()
    if "fused_moe_kernel" in name:
        return "moe_gemm_ms"
    if any(pattern in name for pattern in (
        "scaled_int8_quant", "per_token_quant_int8", "per_token_int8_quant",
    )):
        return "dynamic_quant_ms"
    if any(pattern in name for pattern in (
        "moe_align_block_size", "topk_softmax", "topk_sigmoid", "topkgating", "moe_sum",
    )):
        return "moe_routing_ms"
    if any(pattern in name for pattern in ("flash_fwd", "flash_attn", "flashattn", "splitkv")):
        return "attention_ms"
    return "other_kernels_ms"


def launch_correlations(events):
    return {
        event.get("args", {}).get("correlation"): event
        for event in events if event.get("cat") in RUNTIME_CATEGORIES and event.get("args", {}).get("correlation")
    }


def decode_windows(events, kernels, launches, cuda_only):
    if cuda_only:
        markers = [
            event["ts"] for event in kernels
            if any(name in event["name"].lower() for name in ("sleep_kernel", "spin_kernel"))
            and event.get("args", {}).get("grid") == [1, 1, 1]
            and event.get("args", {}).get("block") == [1, 1, 1]
        ]
        if len(markers) < 12:
            raise ValueError(f"too few CUDA decode markers: {len(markers)}")
        return [(None, None, first, second) for first, second in zip(markers[2:-2], markers[3:-1])], len(markers)

    all_scopes = sorted(
        (event for event in events if event.get("cat") == "user_annotation"
         and event["name"].startswith("execute_context_")),
        key=lambda event: event["ts"],
    )
    runs = [list(group) for matching, group in itertools.groupby(
        all_scopes, key=lambda event: event["name"] == DECODE_SCOPE
    ) if matching]
    scopes = max(runs, key=len, default=[])
    if len(scopes) < 12:
        observed = Counter(event["name"] for event in all_scopes)
        raise ValueError(f"too few consecutive full-batch decode steps: {observed}")
    starts = [event["ts"] for event in scopes]
    first_kernel = {}
    for kernel in kernels:
        launch = launches.get(kernel.get("args", {}).get("correlation"))
        if launch is None:
            continue
        index = bisect.bisect_right(starts, launch["ts"]) - 1
        if index < 0 or launch["ts"] >= end(scopes[index]):
            continue
        if (launch["pid"], launch["tid"]) != (scopes[index]["pid"], scopes[index]["tid"]):
            continue
        first_kernel.setdefault(index, kernel["ts"])

    windows = []
    for index in range(2, len(scopes) - 2):
        edge, following = first_kernel.get(index), first_kernel.get(index + 1)
        if edge is None or following is None or edge >= following:
            raise ValueError(f"missing consecutive CUDA launch correlations for decode scope {index}")
        windows.append((starts[index], starts[index + 1], edge, following))
    return windows, len(scopes)


def split_gpu_gaps(events, following, start, stop, launches):
    """Split visible GPU idle time at the next operation's CUDA API entry."""
    right = start
    before, after, unknown = 0, 0, 0
    for event in itertools.chain(events, (following,)):
        left = min(stop, event["ts"])
        if left > right:
            launch = launches.get(event.get("args", {}).get("correlation"))
            if launch is None:
                unknown += left - right
            else:
                split = min(left, max(right, launch["ts"]))
                before += split - right
                after += left - split
        right = max(right, min(stop, end(event)))
    return before / 1000, after / 1000, unknown / 1000


def summarize_trace(path, cuda_only):
    events = trace_events(path)
    device = sorted(
        (event for event in events if event.get("cat") in GPU_CATEGORIES),
        key=lambda event: event["ts"],
    )
    kernels = [event for event in device if event["cat"] == "kernel"]
    cpu_scheduler = [
        event for event in events if event.get("cat") == "user_annotation"
        and event["name"] in SCHEDULER_SCOPES
    ]
    cpu_launches = sorted((
        event for event in events if event.get("cat") in RUNTIME_CATEGORIES
        and "launchkernel" in event["name"].lower()
    ), key=lambda event: event["ts"])
    launches = launch_correlations(events)
    windows, contiguous_scopes = decode_windows(events, kernels, launches, cuda_only)
    boundary_events = {event["ts"]: event for event in kernels}
    measurements, counts = [], Counter()
    named_kernel_ms = defaultdict(float)
    for cpu_start, cpu_stop, gpu_start, gpu_stop in windows:
        row = {group: 0.0 for group in GPU_GROUPS}
        gpu_events = [event for event in device if event["ts"] < gpu_stop and end(event) > gpu_start]
        expert_gemms = 0
        for event in gpu_events:
            group = kernel_group(event)
            duration_ms = overlap(event, gpu_start, gpu_stop) / 1000
            row[group] += duration_ms
            if event["cat"] == "kernel":
                named_kernel_ms[(group, event["name"])] += duration_ms
                counts[group] += gpu_start <= event["ts"] < gpu_stop
                if group == "moe_gemm_ms":
                    expert_gemms += gpu_start <= event["ts"] < gpu_stop
        if expert_gemms != 96:
            raise ValueError(f"expected 96 MoE GEMMs per decode step, found {expert_gemms}")

        row["gpu_step_ms"] = (gpu_stop - gpu_start) / 1000
        row["gpu_active_ms"] = interval_union_us(gpu_events, gpu_start, gpu_stop) / 1000
        row["gpu_gap_ms"] = row["gpu_step_ms"] - row["gpu_active_ms"]
        row["gpu_overlap_ms"] = sum(row[group] for group in GPU_GROUPS) - row["gpu_active_ms"]
        before, after, unknown = split_gpu_gaps(
            gpu_events, boundary_events[gpu_stop], gpu_start, gpu_stop, launches
        )
        if abs(before + after + unknown - row["gpu_gap_ms"]) > 0.001:
            raise ValueError("GPU idle time does not match the classified gaps")
        row.update(gpu_gap_before_api_ms=before, gpu_gap_after_api_ms=after, gpu_gap_unknown_ms=unknown)
        if cpu_start is not None:
            row.update(dict.fromkeys(SCHEDULER_SCOPES.values(), 0.0))
            for event in cpu_scheduler:
                if cpu_start <= event["ts"] < cpu_stop:
                    group = SCHEDULER_SCOPES[event["name"]]
                    row[group] += event["dur"] / 1000
                    counts[group] += 1
            row["cuda_launch_api_ms"] = interval_union_us(cpu_launches, cpu_start, cpu_stop) / 1000
        measurements.append(row)
    if not cuda_only:
        for group in SCHEDULER_SCOPES.values():
            if counts[group] != len(measurements):
                raise ValueError(f"expected one {group} per step, found {counts[group]} for {len(measurements)} steps")
    return {
        "trace": str(path),
        "pure_decode_scopes": contiguous_scopes,
        "measured_steps": len(measurements),
        "mean_ms": {key: statistics.mean(row[key] for row in measurements) for key in measurements[0]},
        "median_ms": {key: statistics.median(row[key] for row in measurements) for key in measurements[0]},
        "events_per_step": {group: count / len(measurements) for group, count in counts.items()},
        "largest_kernels": [
            {"group": group, "kernel": name[:320], "ms_per_step": duration / len(measurements)}
            for (group, name), duration in sorted(named_kernel_ms.items(), key=lambda item: -item[1])[:24]
        ],
        "per_step_ms": measurements,
    }


def summarize_arm(root, mode):
    arm = root / mode
    metadata = json.loads((arm / "profile.json").read_text())
    cuda_only = metadata["profiler"]["torch_profiler_activities"] == ["CUDA"]
    traces = sorted((arm / "trace").glob("*.pt.trace.json*"))
    if len(traces) != 1:
        raise ValueError(f"expected one TP1 worker trace for {mode}: {traces}")
    report = summarize_trace(traces[0], cuda_only)
    phases = ("profiled",) if cuda_only else ("reference", "profiled")
    for phase in phases:
        bench = json.loads((arm / f"{phase}.json").read_text())
        report[phase] = {
            key: bench[key] for key in (
                "completed", "total_input_tokens", "total_output_tokens",
                "mean_ttft_ms", "mean_tpot_ms", "output_throughput",
            )
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    comparison = {mode: summarize_arm(args.reports, mode) for mode in ("float", "int8")}
    for key in ("completed", "total_input_tokens", "total_output_tokens"):
        counts = [arm[phase][key] for arm in comparison.values() for phase in ("reference", "profiled") if phase in arm]
        if len(set(counts)) != 1:
            raise ValueError(f"request counts disagree across profile arms: {key} {counts}")
    if comparison["int8"]["mean_ms"]["dynamic_quant_ms"] <= 0:
        raise ValueError("W8A8 trace has no identified dynamic quantization kernels")
    destination = args.reports / "decode-breakdown.json"
    destination.write_text(json.dumps(comparison, indent=2) + "\n")
    for mode, report in comparison.items():
        compact = {key: value for key, value in report.items() if key != "per_step_ms"}
        print("H100_DECODE_BREAKDOWN " + mode + " " + json.dumps(compact), flush=True)
    print(f"H100_DECODE_BREAKDOWN_DONE={destination}")


if __name__ == "__main__":
    main()
