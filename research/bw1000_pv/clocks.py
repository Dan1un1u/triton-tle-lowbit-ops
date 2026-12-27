"""Clock64 diagnostics. Never used to publish a latency or speedup."""

import argparse
import json
from pathlib import Path

import torch
from bench_five import paired
from operator_base import Fixture, distance
from pv_op import Candidate
from pv_stage import Native

LABELS = (
    "stage_k_barrier",
    "qk_scale_exp_lane_peak",
    "v_overwrite",
    "p_reduction_pack",
    "v_visible",
    "pv_and_restore",
    "before_next_k",
    "interior_total",
    "edge_total",
)


def run(f, native, plain, taps):
    base = Candidate(f, native, 256, plain)
    frozen = f.frozen(True).clone()
    ref = base().clone()
    methods = {"plain": base.main}
    buffers = {}
    report = {}
    for num in taps:
        dst = torch.empty_like(ref)
        times = torch.zeros((4 * 4096 // 2, 10), device=dst.device, dtype=torch.int32)
        buffers[num] = times

        def measure(num=num, dst=dst, tm=times):
            return native.launch(f.geometry, base.prepared, dst, base.flags, 256, num, tm)

        y = measure()
        drift = distance(y, ref)
        assert torch.isfinite(y).all() and int(base.flags.sum()) == 0
        print(num, "instrumentation_l2", drift, flush=True)
        report[num] = {"drift": drift, "vs_frozen": distance(y, frozen)}
        methods[f"probe{num}"] = measure
    info, _ = paired(methods, burst=2, rounds=5)
    for num, buf in buffers.items():
        x = buf.double().cpu()
        assert (x[:, -1] > 0).all() and (x[:, :-1] >= 0).all()
        report[num]["us_ratio"] = info["median_us"][f"probe{num}"] / info["median_us"]["plain"]
        data = report[num]["ticks"] = {}
        for i, name in enumerate(LABELS):
            ticks = x[:, i] / x[:, -1] if i < 8 else x[:, i]
            data[name] = dict(
                median=float(ticks.median()),
                p90=float(ticks.quantile(0.90)),
                mean=float(ticks.mean()),
                sum=float(x[:, i].sum()),
            )
        print(num, report[num]["us_ratio"], {k: round(v["median"], 1) for k, v in data.items()}, flush=True)
    notes = []
    if plain == 1119:
        notes.append("QK interval includes publishing V. PV includes publishing K. P includes V barrier.")
        assert all(row["drift"] == 0 for row in report.values())
    if plain in (950, 969):
        notes.append("V handoff overlaps QK and exponent. K handoff overlaps PV. Compare interior_total.")
    if plain == 969:
        notes.append("First V reads moved into P packing. v_visible does not isolate a barrier.")
    return dict(
        binary=native.digest,
        stage=native.source,
        variant=plain,
        clocks=report,
        performance=info,
        overlap=notes,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=int, default=242)
    parser.add_argument("--taps", nargs="+", type=int)
    args = parser.parse_args()
    base = args.base
    data = run(
        Fixture(47, 32768, torch.float16, vendor=False), Native(), base, args.taps or [base + 1, base + 2]
    )
    Path("clocks.json").write_text(json.dumps(data, indent=2) + "\n")
