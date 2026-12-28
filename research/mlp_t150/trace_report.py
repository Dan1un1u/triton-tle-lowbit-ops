"""Parse a diagnostic export on the host. Never report instrumented timings as speed."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean


def read(p):
    return json.loads(p.read_bytes())


def merged(events):
    # One interval per active device. Concurrent kernels are not additive wall time.
    end = 0
    total = 0
    for start, dur, name in sorted(events):
        total += max(start + dur - max(start, end), 0)
        end = max(start + dur, end)
    return total / 1000


def timer(data, by):
    total = Counter()
    count = Counter()
    for a, b, k in data:
        group = by(a, b, k)
        total[group] += b / 1000
        count[group] += 1
    return dict(sum_ms=dict(total), count=dict(count), union_ms=merged(data))


def prefill(data):
    device = sorted(
        (r["ts"], r["dur"], r["name"])
        for r in data
        if r.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and r["dur"] > 0
    )
    (boundary,) = [r["ts"] for r in data if r.get("name") == "FLAGOS_T150_DECODE_BEGIN"]
    all_pre = [ev for ev in device if ev[0] < boundary]
    pr = [ev for ev in all_pre if not ev[2].startswith(("Memcpy", "Memset"))]
    de = [ev for ev in device if ev[0] >= boundary]
    names = [k for _, _, k in pr]
    # Group by verified per-layer landmarks, independent of the Attention implementation.
    index = [i for i, k in enumerate(names) if "moe_compute_" in k or k == "_bins"]
    groups = {}
    spans = []
    right = []
    left = []
    with_comm = []
    for anchor in index:
        combined = names[anchor - 1] == "_top_matched"
        start = anchor - (2 if combined else 5)
        assert "gemm_tcu_h" in names[start], names[start - 1 : anchor + 1]
        assert "_rmsnorm" in names[start - 1]
        left.append(start)
        front = (
            ["topk_fused"]
            if combined
            else ["topk_cast", "topk", "topk_norm", "topk_norm"]
        )
        labels = ["router"] + front
        j = anchor
        if names[j] == "_bins":
            assert names[j : j + 4] == ["_bins", "_carry", "_prefix", "_rewrite"], (
                names[j : j + 5]
            )
            labels += ["route"] * 4
            j += 4
        else:
            labels.append("route")
            j += 1
        if names[j] == "_metadata":
            assert (
                "AllReduce" in names[j + 1]
                and names[j + 2 : j + 7]
                == ["_sizes", "_descriptors", "_own", "_extra", "_owner_gate"]
                and "AllReduce" in names[j + 7]
                and names[j + 8 : j + 10] == ["_finish_packed", "_finish_packed"]
            ), names[j : j + 10]
            labels += [
                "metadata",
                "before_gate",
                "tiles",
                "tiles",
                "expand",
                "expand",
                "gate_handoff",
                "after_gate",
                "scale_pack",
                "scale_pack",
            ]
            j += 10
            if names[j] == "_guard384":
                labels.append("range_shift")
                j += 1
        else:
            assert "expand_expert_input" in names[j] or names[j] == "_fanout"
            labels.append("expand")
            j += 1
            while names[j] in ("_expert_ends", "_fill_tile_experts"):
                labels.append("tiles")
                j += 1
            if names[j] in ("_twin_gate", "_two_halves"):
                assert names[j + 1] == "_finish_packed"
                labels += ["gate_activation", "scale_pack"]
            else:
                assert names[j] == "_expert_block_gemm" and names[j + 1].startswith(
                    "_swiglu"
                )
                labels += ["gate", "swiglu_scale"]
            j += 2
        while names[j] in ("_expert_ends", "_fill_tile_experts"):
            labels.append("tiles")
            j += 1
        assert names[j] in (
            "_expert_block_gemm",
            "_down_store",
            "_stripe_down",
            "_pair_down",
            "_joint_down",
            "_tp_first",
            "_piece",
        )
        end_tp = j + 2
        last_reduce = j + 1
        if names[j] == "_tp_first":
            assert (
                names[j + 1 : j + 4] == ["_tp_step", "_tp_step", "_tp_end"]
                and "AllReduce" in names[j + 4]
                and names[j + 5] == "_tp_finish"
            ), names[j : j + 6]
            labels += [
                "down",
                "down_reduce_send",
                "down_reduce_send",
                "reduce_pack",
                "tp_moe",
                "tp_restore",
            ]
            last_reduce = j + 3
            end_tp = j + 5
        elif names[j] == "_piece" and names[j + 1] == "_overlap":
            assert (
                names[j + 1 : j + 5] == ["_overlap"] * 3 + ["_last"]
                and "AllReduce" in names[j + 5]
                and names[j + 6] == "_read_plain"
            ), names[j : j + 7]
            labels += (
                ["down"]
                + ["down_reduce_send"] * 3
                + ["reduce_pack", "tp_moe", "tp_restore"]
            )
            last_reduce = j + 4
            end_tp = j + 6
        elif names[j] == "_piece":
            assert (
                (
                    (
                        names[j + 1 : j + 3] == ["_weave", "_drain"]
                        and "AllGather" in names[j + 3]
                    )
                    or (
                        names[j + 1 : j + 3] == ["_wave", "_flush"]
                        and "AllReduce" in names[j + 3]
                    )
                )
                and names[j + 4] == "_inflate_one"
                or (
                    names[j + 1 : j + 3] == ["_strip_tx", "_strip_tail"]
                    and "AllReduce" in names[j + 3]
                    and names[j + 4] == "_strip_load"
                )
            ), names[j : j + 5]
            labels += [
                "down",
                "down_reduce_send",
                "reduce_pack",
                "tp_moe",
                "tp_restore",
            ]
            last_reduce = j + 2
            end_tp = j + 4
        elif names[j] in ("_pair_down", "_joint_down"):
            assert (
                names[j + 1] in ("_pair_reduce", "_send")
                and "AllGather" in names[j + 2]
            ), names[j : j + 5]
            labels += ["down", "reduce_pack", "tp_moe"]
            if names[j + 3 : j + 4] in (["_inflate"], ["_inflate_one"]):
                labels.append("tp_restore")
                end_tp += 1
        elif names[j + 1] in (
            "_compress",
            "_merge_encode",
            "_shrink",
            "_stripe_shrink",
            "_nine_send",
        ):
            assert "AllReduce" in names[j + 2] and names[j + 3] in (
                "_allreduce_decode",
                "_sum_decode",
                "_combine",
                "_nine_sum",
            ), names[j : j + 5]
            labels += ["down", "reduce_pack", "tp_moe", "tp_restore"]
            end_tp += 1
        else:
            assert (
                "moe_output_reduce_sum" in names[j + 1] and "AllReduce" in names[j + 2]
            )
            labels += ["down", "reduce", "tp_moe"]
        right.append(end_tp + 1)
        for offset, label in enumerate(labels):
            groups[pr[start + offset][0]] = label
        x, end = pr[start][0], pr[last_reduce][0] + pr[last_reduce][1]
        spans.append((end - x) / 1000)
        with_comm.append((pr[end_tp][0] + pr[end_tp][1] - x) / 1000)
    assert len(index) == 192

    def classify(a, b, k):
        if a in groups:
            return groups[a]
        if "cclDevKernel" in k or "ncclKernel" in k:
            return "tp_other"
        if k.startswith("_rmsnorm"):
            return "norm"
        if k in ("_scaled_gemm",) or "scaled_int8_quant" in k:
            return "dense"
        if "Gemm_tcu_mr" in k:
            return "head"
        if k in (
            "Kernel",
            "_prefill",
            "_write_prefill_kv",
            "_quantize_prefill_query",
            "_both",
            "_norm_bound_partials",
            "_stats",
            "_stage_kv_tiles",
            "_summarize",
        ):
            return "attention_named"
        if "Memcpy" in k:
            return "copies"
        return "other"

    report = timer(all_pre, classify)
    report["span_ms"] = (max(a + b for a, b, k in all_pre) - all_pre[0][0]) / 1000
    report["device_gap_ms"] = report["span_ms"] - report["union_ms"]
    report["overlap_ms"] = sum(report["sum_ms"].values()) - report["union_ms"]
    report["router_through_reduce_ms"] = sum(spans)
    report["router_through_tp_ms"] = sum(with_comm)
    report["moe_chunk_spans_ms"] = [
        sum(spans[j : j + 48]) for j in range(0, len(spans), 48)
    ]
    report["operations"] = []
    for idx, (first, last) in enumerate(zip(left, right)):
        time = timer(pr[first:last], classify)
        report["operations"].append(
            dict(
                chunk=idx // 48,
                layer=idx % 48,
                router_until_reduce_ms=spans[idx],
                router_until_tp_ms=with_comm[idx],
                exclusive_by_stream_ms=time["sum_ms"],
                gap_ms=with_comm[idx] - time["union_ms"],
            )
        )
    report["moe_components_by_chunk_ms"] = []
    for j in range(0, len(index), 48):
        chunk = [x for x in pr[left[j] : right[j + 47]] if x[0] in groups]
        report["moe_components_by_chunk_ms"].append(timer(chunk, classify)["sum_ms"])

    def runtime(pre):
        cpu = [
            (r["ts"], r["dur"], r["name"])
            for r in data
            if r.get("cat") in ("cuda_runtime", "cuda_driver")
            and ("Synchronize" in r["name"] or "GraphLaunch" in r["name"])
            and (r["ts"] < boundary) == pre
        ]
        return timer(cpu, lambda a, b, k: k)

    return dict(
        prefill=report,
        decode_external=timer(de, classify),
        host_pre=runtime(True),
        host_de=runtime(False),
    )


def diagnostic(folder):
    report = read(folder / "requests.json")
    assert report["completed"] and report["effective_graph"] == "FULL_DECODE_ONLY"
    out = {}
    segments = [w["segments"] for w in report["samples"][0]["workers"]]
    trusted = set.intersection(
        *[{s["step"] for s in seg if s.get("valid", True)} for seg in segments]
    )
    assert len(trusted) >= 6, ("insufficient paired diagnostic samples", trusted)
    for rank in range(2):
        rows = read(folder / f"kernel-rank{rank}.json")["traceEvents"]
        result = prefill([r for r in rows if r.get("ph") == "X"])
        del rows
        requests = report["samples"] + [report["profiled_request"]]
        workers = [
            next(w for w in item["workers"] if w["rank"] == rank) for item in requests
        ]
        assert all(w["graph_replays"] == 127 for w in workers)
        samples = [s for s in workers[0]["segments"] if s["step"] in trusted]
        result["graph_timings"] = workers[0]["segments"]
        result["excluded"] = [
            s["step"] for s in workers[0]["segments"] if s["step"] not in trusted
        ]
        assert all(
            x["calls"][k] == 48
            for x in samples
            for k in ("router", "gate", "swiglu", "down", "reduce", "moe")
        )
        result["graph"] = dict(
            steps=[x["step"] for x in samples],
            events=samples[0]["event_nodes"],
            nodes=samples[0]["unmodified_nodes"],
            calls=samples[0]["calls"],
            tagged_ms=mean(x["graph_ms"] for x in samples),
            ms_per_step={
                k: mean(x["exclusive_ms"][k] for x in samples)
                for k in samples[0]["exclusive_ms"]
            },
        )
        result["trace_phase_ms"] = {
            key: report["profiled_request"][key] * 1e3
            for key in ("prefill_s", "decode_s", "wall_s")
        }
        out[str(rank)] = result
        print(
            rank,
            "GPU ms",
            {k: round(v, 2) for k, v in result["prefill"]["sum_ms"].items()},
        )
        print(
            rank,
            "scopes ms/step",
            {k: round(v, 4) for k, v in result["graph"]["ms_per_step"].items()},
        )
        print(
            rank,
            "router to reduce",
            round(result["prefill"]["router_through_reduce_ms"], 2),
            "device span",
            round(result["prefill"]["span_ms"], 2),
            "gaps",
            round(result["prefill"]["device_gap_ms"], 2),
        )
    return out


def counters(path):
    metrics = []
    match = r"^\s{4}([^\s].*?)\s{2,}([0-9.]+)\s+(\S+)\s*$"
    for line in path.read_text().splitlines():
        if line.startswith("  Kernel: "):
            k = line[10:].split(" (")[0]
            metrics.append(dict(kernel=k))
        if not metrics:
            continue
        m = re.match(match, line)
        if m:
            name, value, unit = m.groups()
            metrics[-1][name] = [float(value), unit]
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--counters", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    output = counters(a.folder / "counters.txt") if a.counters else diagnostic(a.folder)
    a.output.write_text(json.dumps(output, indent=1))
