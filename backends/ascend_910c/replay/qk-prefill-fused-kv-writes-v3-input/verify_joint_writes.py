"""Check the byte-level append contract before comparing fused write latency."""
import argparse
import collections
import csv
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch_npu
from triton.compiler.errors import MLIRCompilationError

from kv_tile import write_rows
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import cache
from verify_headwise import FIXTURE_SHA, QUERY, KEYS, capture
from verify_kv_write import compare
from verify_prefix import setup
from write_joint import write_joint


def profile(out, call, metric):
    out.mkdir()
    p = torch_npu.profiler
    settings = p._ExperimentalConfig(
        profiler_level=p.ProfilerLevel.Level2, aic_metrics=getattr(p.AiCMetrics, metric),
        data_simplification=False,
    )
    with p.profile(activities=[p.ProfilerActivity.NPU, p.ProfilerActivity.CPU],
                   on_trace_ready=p.tensorboard_trace_handler(str(out)),
                   experimental_config=settings) as record:
        for _ in range(3):
            call()
            torch.npu.synchronize()
            record.step()
    csv_path, = out.rglob("kernel_details.csv")
    with csv_path.open() as source:
        rows = list(csv.DictReader(source))
    assert rows, metric
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["Name"]].append(row)
    fields = ("Duration(us)", "aic_mac_time(us)", "aic_scalar_time(us)", "aic_mte2_time(us)",
              "aic_fixpipe_time(us)", "aiv_vec_time(us)", "aiv_scalar_time(us)", "aiv_mte2_time(us)",
              "aiv_mte3_time(us)", "aic_GM_to_L1_datas(KB)", "aic_L0C_to_GM_datas(KB)",
              "aiv_GM_to_UB_datas(KB)", "aiv_UB_to_GM_datas(KB)")
    def numbers(items, field):
        return [float(r[field]) for r in items if r.get(field, "") not in ("", "N/A", "-")]
    totals = {
        name: {"count": len(items),
               "mean_sum_over_one_call": {f: sum(numbers(items, f)) / 3 for f in fields if numbers(items, f)}}
        for name, items in groups.items()
    }
    return {"csv": str(csv_path.relative_to(out.parent)), "sha256": digest(csv_path),
            "kernel_number": len(rows), "groups": totals}


CONFIGS = {
    "split32": (32, False, False, False, False),
    "interleaved32": (32, True, True, False, False),
    "fused32": (32, True, False, False, False),
    "fused32_nearest": (32, True, False, True, False),
    "fused32_nearest_input_max": (32, True, False, True, True),
}


def run(indir, report, fixture, dtype):
    (_, key, value), (_, _, _, slots), v_scale, _, storage, _ = setup(fixture, dtype)
    begin = KEYS - QUERY
    key, value, slots = key[begin:].clone(), value[begin:].clone(), slots[begin:].clone()
    assert slots.unique().numel() == QUERY
    cohort = report["trials"][str(dtype)] = {"arms": {}, "checks": {}}
    output = indir / str(dtype)
    output.mkdir()
    calls, graphs, snapshots = {}, {}, {}

    for arm, (rows, single_launch, interleave, magic, input_max) in CONFIGS.items():
        resident = storage.clone()
        kc, vc = (cache.view_reserved_kv_page(t, 8) for t in resident)

        def append(kc, vc, rows, single_launch, interleave, magic, input_max):
            if single_launch:
                write_joint(key, value, slots, kc, vc, v_scale,
                            rows=rows, interleave=interleave, magic_round=magic, input_max=input_max)
            else:
                write_rows(key, kc, slots, None, tile=rows)
                write_rows(value, vc, slots, v_scale, tile=rows)

        call = partial(append, kc, vc, rows, single_launch, interleave, magic, input_max)
        try:
            graph = capture(call)
        except MLIRCompilationError as error:
            if arm in ("split32", "fused32"):
                raise
            diagnostic = [line.strip() for line in str(error).splitlines()
                          if "error" in line.lower() and not line.startswith("///")]
            cohort["arms"][arm] = {"compile_failure": diagnostic[:8] or str(error).splitlines()[-8:]}
            continue
        calls[arm], graphs[arm], snapshots[arm] = call, graph, (resident, kc, vc)

    assert any(arm.startswith("fused") for arm in calls)
    original = (key.clone(), value.clone(), slots.clone())
    for case in ("nominal", "changed_values", "rounding_ties", "reordered_and_invalid_slots", "restored"):
        if case == "changed_values":
            key[:32].mul_(-2)
            value[16:48].mul_(-2)
        elif case == "rounding_ties":
            ties = torch.tensor([-127.0, -126.5, -127.5, -6.5, -5.5, -0.5, 0.5, 5.5,
                                 6.5, 126.5, 127.5], device=value.device)
            key[:16, :, :11].copy_(ties.clamp(-127, 127))
            key[:16, :, 11:].zero_()
            key[16:32].zero_()
            value[:16, :, :11].copy_(ties * v_scale.view(1, 2, 1))
        elif case == "reordered_and_invalid_slots":
            slots.copy_(slots.roll(19))
            slots.copy_(slots.view(-1, 2).flip(1).flatten())
            slots[:2] = -1
            slots[2] = KEYS
        elif case == "restored":
            for tensor, expected in zip((key, value, slots), original):
                tensor.copy_(expected)
        for arm, graph in graphs.items():
            snapshots[arm][0].copy_(storage)
            graph()
        torch.npu.synchronize()

        base = snapshots["split32"][0].view(torch.uint8)
        evidence = {}
        for arm, (raw, kc, vc) in snapshots.items():
            byte_match = torch.equal(base, raw.view(torch.uint8))
            if arm in ("split32", "fused32"):
                assert byte_match, (arm, str(dtype), case)
            if not byte_match:
                evidence[arm] = {"exact": False, "different_bytes": int(
                    (base != raw.view(torch.uint8)).sum().item())}
                cohort["arms"].setdefault(arm, {}).setdefault("mismatched_cases", []).append(case)
                continue
            evidence[arm] = {
                "cache_bytes": raw.numel() * raw.element_size(),
                "exact": byte_match,
                "key": compare(kc, key, slots, None),
                "value": compare(vc, value, slots, v_scale),
            }
        cohort["checks"][case] = evidence
        publish(indir, report, "joint_kv_checked", {"dtype": str(dtype), "case": case})

    eligible = {arm: graph for arm, graph in graphs.items() if arm not in cohort["arms"]}
    samples = timed_arms(eligible, rounds=24)
    cohort["samples_ms"] = samples
    cohort["median_ms"] = {arm: median(times) for arm, times in samples.items()}
    publish(indir, report, "joint_kv_latency", {"dtype": str(dtype), "median_ms": cohort["median_ms"]})
    if dtype == torch.float16:
        cohort["profiles"] = {arm: profile(output / arm, fn, "PipeUtilization")
                              for arm, fn in calls.items() if arm in eligible}
    cohort["completed"] = True
    publish(indir, report, "joint_kv_complete", {"dtype": str(dtype)})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    assert digest(args.fixture) == FIXTURE_SHA
    report = {"fixture_sha256": FIXTURE_SHA, "device": torch.npu.get_device_name(),
              "source_sha256": digest(Path(__file__).with_name("write_joint.py")), "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run(args.output, report, args.fixture, dtype)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
