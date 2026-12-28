"""Align separate rank diagnostics. Host spans never get added to kernel totals."""

from collections import defaultdict
from pathlib import Path
import argparse
import json
from statistics import mean


PREFILL = {
    "routing": ("router",),
    "topk": ("topk", "topk_cast", "topk_norm", "topk_fused"),
    "sort": ("route", "tiles", "metadata"),
    "expand": ("expand",),
    "gate_act": ("gate", "gate_activation", "gate_handoff"),
    "act_scale": ("swiglu_scale", "scale_pack", "range_shift"),
    "down": ("down",),
    "mixed": ("down_reduce_send",),
    "merge": ("reduce", "reduce_pack"),
    "comm": ("tp_moe", "before_gate", "after_gate"),
    "restore": ("tp_restore",),
}
DECODE = {
    k: (v,)
    for k, v in zip(
        ("routing", "topk", "gate_act", "act_scale", "down", "merge", "comm"),
        ("router", "topk", "gate", "swiglu", "down", "reduce", "tp_moe"),
    )
}


def read(path):
    return json.loads(path.read_bytes())


def group(d, labels):
    return {name: sum(d.get(k, 0.0) for k in keys) for name, keys in labels.items()}


def pre(ops):
    hist = defaultdict(float)
    tot = 0.0
    gap = 0.0
    for op in ops:
        tot += op["router_until_tp_ms"]
        gap += op["gap_ms"]
        for name, dt in op["exclusive_by_stream_ms"].items():
            hist[name] += dt
    covered = {k for keys in PREFILL.values() for k in keys}
    assert set(hist) <= covered, set(hist) - covered
    cost = group(hist, PREFILL)
    overlap = sum(cost.values()) + gap - tot
    # ns durations vs floating trace timestamps. Preserve sub-us residuals.
    assert gap >= -1.0e-5 and overlap >= -0.001
    return dict(
        ms=cost,
        span=tot,
        gap=gap,
        overlap=max(0, overlap),
        roundoff=min(0, overlap),
        n=len(ops),
    )


def summarize(r):
    p = r["prefill"]
    assert len(p["operations"]) == 192
    summary = pre(p["operations"])
    assert abs(summary["span"] - p["router_through_tp_ms"]) < 1e-5
    summary["chunks"] = [pre(p["operations"][i : i + 48]) for i in range(0, 192, 48)]
    summary["device_span"] = p["span_ms"]
    summary["device_gap"] = p["device_gap_ms"]
    summary["device_union"] = p["union_ms"]
    summary["host_sync"] = r["host_pre"]
    g = r["graph"]
    assert len(g["steps"]) >= 6 and g["calls"]["moe"] == 48
    assert abs(g["ms_per_step"].get("moe", 0)) < 1e-5
    dec = group(g["ms_per_step"], DECODE)
    by_step = {
        s["step"]: group(s["exclusive_ms"], DECODE)
        for s in r["graph_timings"]
        if s["step"] in g["steps"]
    }
    assert all(
        abs(mean(o[k] for o in by_step.values()) - t) < 1e-6 for k, t in dec.items()
    )
    output = dict(
        ms=dec,
        span=sum(dec.values()),
        instrumented_graph_ms=g["tagged_ms"],
        graph_nodes=g["nodes"],
        event_markers=g["events"],
        steps=g["steps"],
        rows=by_step,
        outside_graph_device_union_ms_127=r["decode_external"]["union_ms"],
        host_intervals=r["host_de"],
    )
    return dict(prefill=summary, decode=output)


def comparison(paths):
    arms = {}
    for p in paths:
        source = read(p)
        assert set(source) == {"0", "1"}
        arms[p.stem] = {k: summarize(r) for k, r in source.items()}
    for phase in ("prefill", "decode"):
        print(phase, "(ms/request)" if phase == "prefill" else "(ms/instrumented step)")
        print(
            "stage",
            *(name + " rank " + rank for name, arm in arms.items() for rank in arm),
        )
        view = [x[phase] for a in arms.values() for x in a.values()]
        for k in view[0]["ms"]:
            print(k, *(round(x["ms"][k], 5) for x in view))
        print("span", *(round(x["span"], 5) for x in view))
    return dict(
        arms=arms,
        notes=[
            "Prefill ms per request: sum of 192 router-to-TP spans, including inter-kernel gaps.",
            "Decode ms per instrumented step: 48 layers, mean of paired valid samples. The packet moves communication inside merge.",
            "No sum across ranks. Do not add host intervals to device totals or scale marked steps to predict wall time.",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path, nargs="+")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(comparison(args.traces), indent=1, allow_nan=False) + "\n"
    )
