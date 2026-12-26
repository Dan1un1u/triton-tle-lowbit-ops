"""Real single-card A/B using W8A8 prefill hooks and the existing Decode graph."""

import argparse
import json
import statistics
from pathlib import Path

from bw1000_official_aiter_graph import publish, sample_request
from pv_common import BASE, add_evaluation, inputs, install, measure, rpc, sampler


def pair(engine, report, rounds):
    assert not report["natural"]
    prompt, _ = inputs()
    params = sampler()
    report["arm"] = "interleaved"
    p = Path("paired.json")
    publish(p, report)
    # AB then BA. Warm-up and check both paths before retaining any times.
    for i in range(-2, rounds):
        for enabled in (False, True) if i % 2 == 0 else (True, False):
            arm = "pv" if enabled else "frozen"
            assert rpc(engine, "select_pv", enabled) == enabled
            item = sample_request(engine, prompt, params, i)
            item["arm"] = arm
            audit = item["audit"]
            assert (audit["pv"] is not None) == enabled
            assert audit["attention_kv_lengths"] == {k * 8192: 48 for k in range(1, 5)}
            if enabled:
                assert audit["pv"]["calls"] == sum(len(x) for x in report["coverage"].values())
                assert audit["pv"]["variant"] == report["variant"]
            else:
                assert (
                    audit["feature_dispatch"]["wave_fragment_schedule"] == 48
                    and audit["feature_dispatch"]["wave_token_query"] == 144
                )
            print(
                i,
                arm,
                *(round(item[k], 6) for k in ("prefill_s", "decode_s", "wall_s")),
                audit["pv"],
                flush=True,
            )
            report["warmup" if i < 0 else "samples"].append(item)
            publish(p, report)
    report["median"] = {
        arm: {
            k: statistics.median(r[k] for r in report["samples"] if r["arm"] == arm)
            for k in ("prefill_s", "decode_s", "wall_s")
        }
        for arm in ("pv", "frozen")
    }
    report["complete"] = True
    publish(p, report)
    print(report["median"], flush=True)


def profile_pair(engine, report):
    assert not report["natural"]
    # Trace separate requests only. Never include them in pair() or measure().
    assert rpc(engine, "select_pv", False) is False
    assert rpc(engine, "restore_trace_annotations")["enabled"]
    prompt, _ = inputs()
    for name, enabled in (("frozen", False), ("pv", True)):
        assert rpc(engine, "select_pv", enabled) == enabled
        assert rpc(engine, "start_native_profile", f"/work/{name}.trace.json") == 0
        try:
            row = sample_request(engine, prompt, sampler(), -3)
            assert (row["audit"]["pv"] is not None) == enabled
        finally:
            assert engine.collective_rpc("stop_native_profile", timeout=360) == [0]
        out = {k: report[k] for k in ("complete", "graph_mode", "binary", "stage", "policy", "coverage")}
        out.update(portable_capture=report["capture"], profiled=row, median=report["median"][name])
        publish(Path(f"{name}.json"), out)
        print("profile", name, row["audit"]["pv"], flush=True)


def main():
    from vllm import LLM

    p = argparse.ArgumentParser(description=__doc__)
    add_evaluation(p)
    p.add_argument("--variant", type=int, required=True)
    p.add_argument("--keys", type=int, nargs="+", choices=(16384, 24576, 32768), default=[32768])
    p.add_argument(
        "--tail",
        type=int,
        default=256,
        help="-1 BW, -2 BW wide, 0 T150, positive multiple of 128 for fixed",
    )
    p.add_argument("--profile", action="store_true", help="After the paired fixed run, trace both arms")
    p.add_argument("--solo", action="store_true", help="Test the candidate without interleaved controls")
    args = p.parse_args()
    proof = json.loads(Path("/work/proof.json").read_bytes())
    assert proof["verified"] and args.variant in proof["args"]["variants"]
    assert args.tail == proof["args"]["tail"]
    assert {case["dtype"] for case in proof["tests"]} == {"fp16", "bf16"}
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="pv_worker.Audit",
    )
    engine = LLM(**options)
    report = install(engine, True, args.natural)
    report.update(arm="pv", options=options)
    report.update(rpc(engine, "arm_pv", args.variant, sorted(set(args.keys)), args.tail))
    print("proof", report["binary"], report["policy"], flush=True)
    assert not (args.profile and (args.natural or args.solo))
    if args.natural or args.solo:
        assert rpc(engine, "select_pv", True)
        measure(engine, report, args)
    else:
        pair(engine, report, args.rounds)
        if args.profile:
            profile_pair(engine, report)


if __name__ == "__main__":
    main()
