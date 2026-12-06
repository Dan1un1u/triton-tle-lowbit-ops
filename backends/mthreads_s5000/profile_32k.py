"""Summarize non-overlapping MUSA device time and plot stage-wise shares."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


GROUPS = {
    "Attention/KV": (r"attn|attention|decode_grouped_pages|decode_separate_page_mmas|decode_pair_contiguous_scales|flash_atten|reshape_and_cache|paged_kv|kv_cache|prefill_stage_values|fmha|_combine_decode_with_tail|flagos_prefill_kv_pipeline_k64", "#3267a8"),
    "MoE": (r"down_and_route|GroupedProjection|moe|expert|grouped.*(?:gemm|matmul)|swiglu|silu_and_mul|topk_softmax|gate_up_pairs|FlagosPrefillDownStagedScales|FlagosGateSplitTail|Gate_packed_columns|FlagosDownNativeStore", "#d17a36"),
    "RMSNorm/RoPE": (r"rms.?norm|rotary|rope", "#39845f"),
    "GEMM": (r"gemm|gemv|matmul|scaled_mm|decode_dot4", "#7866a6"),
    "Quantization": (r"quantize|dequant|dynamic_quant|scaled_int8", "#367e89"),
    "Transfer": (r"memcpy|memset|allreduce|all_reduce|allgather|all_gather|reduce_scatter", "#aa5166"),
    "Other": (r".*", "#737986"),
}
DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset", "musa_kernel"}
SHARED_ROUTE_SORT = re.compile(r"glbl_shuffle_kernel|ScanPartSumShflKernel|radix_sort_local_kernel")
ARM_LABELS = {
    "bf16": "Image BF16",
    "w8a8": "Image W8A8",
    "vendor-w8a8": "Image W8A8 (adapted)",
    "portable": "Shared W8A8",
}


def marker(events, name):
    points = [event["ts"] for event in events if event.get("cat") == "user_annotation" and event.get("name") == name]
    if len(points) != 1:
        raise ValueError(f"expected one {name} annotation, found {len(points)}")
    return points[0]


def group(name, shared_route_sort=False):
    if shared_route_sort and SHARED_ROUTE_SORT.search(name):
        return "MoE"
    return next(key for key, (pattern, _) in GROUPS.items() if re.search(pattern, name, re.IGNORECASE))


def stage(events, begin, end, shared_route_sort=False):
    if end <= begin:
        raise ValueError("invalid profiling phase time range")
    changes = []
    names = Counter()
    durations = defaultdict(float)
    for event in events:
        ts = event.get("ts", 0)
        lo, hi = max(begin, ts), min(end, ts + event.get("dur", 0))
        if hi <= lo:
            continue
        name = event["name"]
        kind = group(name, shared_route_sort)
        changes.extend(((lo, 1, kind), (hi, -1, kind)))
        durations[name] += hi - lo
        names[name] += 1

    active, totals = Counter(), defaultdict(float)
    past = begin
    for point, delta, kind in sorted(changes):
        if active and point > past:
            interval = (point - past) / len(active)
            for key in active:
                totals[key] += interval
        active[kind] += delta
        if active[kind] == 0:
            del active[kind]
        past = point
    busy = sum(totals.values())
    if not busy:
        raise ValueError("no MUSA device kernel activity in phase")
    return {
        "trace_wall_ms": (end - begin) / 1000,
        "device_busy_ms": busy / 1000,
        "device_spans": sum(names.values()),
        "module_ms": {key: totals[key] / 1000 for key in GROUPS},
        "module_share_pct": {key: 100 * totals[key] / busy for key in GROUPS},
        "shared_route_sort_raw_ms": sum(value for name, value in durations.items() if SHARED_ROUTE_SORT.search(name)) / 1000
        if shared_route_sort else None,
        "largest_kernel_spans": [
            {"name": key, "raw_ms": elapsed / 1000, "calls": names[key], "module": group(key, shared_route_sort)}
            for key, elapsed in sorted(durations.items(), key=lambda item: -item[1])[:16]
        ],
    }


def summarize(trace_path, timings_path, profile_timings_path=None):
    events = json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"]
    stats = json.loads(timings_path.read_text(encoding="utf-8"))
    if not stats.get("completed") or not stats.get("median") or stats.get("effective_graph") != "FULL_DECODE_ONLY":
        raise ValueError("formal timing must have valid graph samples")
    profile_stats = stats
    if profile_timings_path is not None:
        profile_stats = json.loads(profile_timings_path.read_text(encoding="utf-8"))
        keys = ("arm", "vllm", "torch", "triton", "effective_graph", "effective_async_scheduling",
                "effective_kv_blocks", "options", "dispatch", "input_token_sha256", "output_token_sha256",
                "requested_attention_backend", "physical_device")
        if any(stats.get(key) != profile_stats.get(key) for key in keys):
            raise ValueError("the formal samples and device trace used different configurations")
    profile = profile_stats.get("profiled_request", {})
    if not profile_stats.get("completed") or profile.get("worker", {}).get("graph_replays") != stats["output_tokens"] - 1:
        raise ValueError("the device trace must include the complete captured Decode path")
    kernel_events = prepare_events(events)
    begin = marker(events, "FLAGOS_S5000_PREFILL_BEGIN")
    decode = marker(events, "FLAGOS_S5000_DECODE_BEGIN")
    end = marker(events, "FLAGOS_S5000_REQUEST_END")
    # On this worker these three MUSA kernels have aten::sort as their
    # Prefill parent and are replayed by the portable expert routing sort.
    shared_route_sort = stats["arm"] == "portable"
    return {
        "arm": stats["arm"], "median_s": stats["median"], "vllm": stats["vllm"],
        "input_tokens": stats["input_tokens"], "output_tokens": stats["output_tokens"],
        "kv_page_tokens": stats["options"]["block_size"],
        "prefill_chunk_tokens": stats["options"]["max_num_batched_tokens"],
        "graph": stats["effective_graph"], "dispatch": stats["dispatch"],
        "formal_samples": len(stats["samples"]), "profile_worker": profile["worker"],
        "trace_categories": dict(Counter(event.get("cat", "") for event in events)),
        "Prefill": stage(kernel_events, begin, decode, shared_route_sort),
        "Decode": stage(kernel_events, decode, end, shared_route_sort),
    }


def prepare_events(events):
    return [event for event in events if event.get("cat") in DEVICE_CATEGORIES and event.get("ph") == "X"]


def plot(summaries, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {key: color for key, (_, color) in GROUPS.items()}
    labels = []
    for summary in summaries:
        label = ARM_LABELS[summary["arm"]]
        if "MateAttentionImpl" in summary["dispatch"]["attention_impls"]:
            label = label.replace(" (adapted)", "") + " (MATE)"
        labels.append(label)
    page_sizes = {summary.get("kv_page_tokens") for summary in summaries}
    page_caption = f", KV page {next(iter(page_sizes))}" if len(page_sizes) == 1 and None not in page_sizes else ""
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 6.0), squeeze=False)
    fig.suptitle("MTT S5000  |  Qwen3-30B-A3B  |  32K input, 128 output", x=0.18, ha="left", fontsize=15)
    for ax, phase in zip(axes.flat, ("Prefill", "Decode")):
        ax.set_title(phase, loc="left", fontsize=12, fontweight="bold")
        for row, summary in enumerate(summaries):
            shares = summary[phase]["module_share_pct"]
            left = 0
            for key, color in colors.items():
                value = shares[key]
                ax.barh(row, value, left=left, height=0.55, color=color)
                if value >= 4.5:
                    ax.text(left + value / 2, row, f"{value:.1f}%", ha="center", va="center",
                            color="white", fontsize=9, fontweight="bold")
                left += value
            busy = summary[phase]["device_busy_ms"]
            median = summary["median_s"][phase.lower() + "_s"]
            ax.text(103, row, f"{busy / 1000:.3f} s device  |  {median:.3f} s wall", va="center", fontsize=8)
        ax.set_yticks(range(len(summaries)), labels=labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 137)
        ax.set_xticks(range(0, 101, 25), [f"{value}%" for value in range(0, 101, 25)])
        for border in ("left", "right", "top"):
            ax.spines[border].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend([Patch(facecolor=color) for color in colors.values()], list(colors), loc="lower center",
               bbox_to_anchor=(0.5, 0.08), frameon=False, ncol=len(colors), fontsize=8)
    fig.text(0.18, 0.045, f"Single card, TP=1, FULL_DECODE_ONLY{page_caption}. Shares use device spans grouped by kernel name. "
                          "Wall medians exclude profiling.", fontsize=8, color="#49505d")
    fig.subplots_adjust(left=0.18, right=0.99, top=0.87, bottom=0.20, hspace=0.57)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("trace", type=Path)
    summary.add_argument("timings", type=Path)
    summary.add_argument("output", type=Path)
    summary.add_argument("--profile-timings", type=Path)
    figure = sub.add_parser("plot")
    figure.add_argument("output", type=Path)
    figure.add_argument("summaries", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "summarize":
        result = summarize(args.trace, args.timings, args.profile_timings)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        plot([json.loads(path.read_text(encoding="utf-8")) for path in args.summaries], args.output)


if __name__ == "__main__":
    main()
