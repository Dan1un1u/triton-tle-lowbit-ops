"""Compare Cube score writeback schedules on the retained C8 Attention boundary."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from bench_shared_joint_kv import compact_codes, quantize_channels, reference_arguments
from bench_shared_main_k import PINS, pytorch_reference
from c8_prefill_source import write_prefill
from c8_shared_prefill import C8_PAGE, CONTEXT, DIM, KV_HEADS, SharedNZPrefill
from profile_shared_attention_core import profile_graph
from replay_fallback import Replay, capture, graph_samples
from replay_guard import error
from test_writeback import cann_calls


BASELINE = "s8"
BASELINE_SHA = "828a642e8f52487415fe196eacc39ed24cd6bb79b826332adadab46d13f27bef"
SUITES = {
    "writeback": {
        "deferred": "two separate REQ8 writes after both tiles finish in first two pairs",
        "paired": "one multi-ND REQ8 write per pair with deferred schedule",
        "hoisted": "set fixed REQ8 controls once per query block with original write schedule",
    },
    "signals": {
        "late_signals": "two REQ8 writes and two notifications, both after the second write",
        "paired_signal": "two REQ8 writes with a single Cube to Vector notification per pair",
    },
    "dma": {
        "early_k2": "before the first REQ8 write, issue the second K read to its original L1 slot",
    },
}


def publish(output, report):
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def verify(replay, shared, packed, scales, k_codes, v_codes, variants, *, force, context=CONTEXT, log_variants=False):
    query = replay.q
    if force:
        query = query.clone()
        query[:, 3].mul_(32)
    key_scale, value_scale = (scale.cpu() for scale in scales)
    q, k, v, _ = reference_arguments(query, k_codes, v_codes, key_scale, value_scale, replay.q.device)
    expected, flags = pytorch_reference("s8")(q, k, v, shared.table, shared.ones, context, query.dtype)
    planned_rejects = int((~flags.bool().all(dim=1)).sum())
    if force:
        assert planned_rejects > 0
    shared.prepare_query(query, scales[0], BASELINE, native_q=True)
    baseline = torch.empty_like(query)
    shared.attend(packed, scales, context, baseline, BASELINE, observe=True)
    baseline_flags = shared.reject_flags.clone()
    torch.npu.synchronize()
    baseline_error = error(baseline, expected)
    actual_rejects = int((~baseline_flags.bool().all(dim=1)).sum())
    assert baseline_error["complete"] < .01 and baseline_error["finite"]
    if force:
        assert actual_rejects > 0

    report = {BASELINE: dict(baseline_error, bitwise=True, flags_equal=True,
                             rejected=actual_rejects, reference_rejected=planned_rejects)}
    for variant in variants:
        result = torch.empty_like(query)
        if log_variants:
            print("FLAGOS_C8_VERIFY_DISPATCH", context, force, variant, flush=True)
        shared.attend(packed, scales, context, result, variant, observe=True)
        torch.npu.synchronize()
        checks = error(result, expected)
        report[variant] = dict(checks, bitwise=result.equal(baseline),
                               flags_equal=shared.reject_flags.equal(baseline_flags),
                               rejected=int((~shared.reject_flags.bool().all(dim=1)).sum()),
                               reference_rejected=planned_rejects)
    return report


def eligible(checks, variant):
    return all(row[variant]["complete"] < .01 and row[variant]["finite"] and
               row[variant]["bitwise"] and row[variant]["flags_equal"] for row in checks.values())


def savings_between(samples, base, variant):
    savings = [x - y for x, y in zip(samples[base], samples[variant], strict=True)]
    return {"median_saved_ms": median(savings), "faster_pairs": sum(x > 0 for x in savings)}


def run_rank(rank, out, report, binaries, variants):
    replay = Replay(Path("/real-fixtures"), rank, out.parent)
    assert replay.sha == PINS[rank]
    device = replay.q.device
    shared = SharedNZPrefill(replay.module, device, out.parent / f"score-write-rank{rank}", binaries)
    kc, sk = quantize_channels(replay.k)
    vc, sv = quantize_channels(replay.v)
    scales = (sk.to(device), sv.to(device))
    shape = (CONTEXT // C8_PAGE + 1, KV_HEADS, DIM // 32, C8_PAGE, 32)
    packed = tuple(torch.empty(shape, device=device, dtype=torch.int8) for _ in range(2))
    write_prefill((replay.k, replay.v), scales, packed, 64)
    assert compact_codes(packed[0]).equal(kc) and compact_codes(packed[1]).equal(vc)
    shared.prepare_value(packed[1], scales[1])
    result = dict(fixture_sha256=replay.sha, checks={}, timings_ms={}, profiles={})
    report["ranks"][str(rank)] = result
    for name, force in (("actual", False), ("forced_fallback", True)):
        result["checks"][name] = verify(replay, shared, packed, scales, kc, vc, variants, force=force)
        publish(out, report)
        print("FLAGOS_FIXPIPE_CORRECT", rank, name,
              {variant: row["bitwise"] and row["flags_equal"] and row["complete"] < .01
               for variant, row in result["checks"][name].items()}, flush=True)
    included = [mode for mode in (BASELINE, *variants) if eligible(result["checks"], mode)]
    result["included"] = included
    shared.prepare_query(replay.q, scales[0], BASELINE, native_q=True)
    begin = CONTEXT - replay.q.shape[0]
    tail = (replay.k[begin:], replay.v[begin:])
    ready, complete = cann_calls(replay)
    calls = dict(ready_cann_fp16=ready, complete_cann_fp16=complete)
    targets = {}

    def update(mode, target):
        write_prefill(tail, scales, packed, 64, begin=begin)
        shared.prepare_value(packed[1], scales[1], begin=begin)
        return shared.run(replay.q, packed, scales, CONTEXT, target, mode, native_q=True)

    for mode in included:
        targets[mode] = (torch.empty_like(replay.q), torch.empty_like(replay.q))
        calls[f"ready_{mode}"] = partial(shared.attend, packed, scales, CONTEXT, targets[mode][0], mode)
        calls[f"complete_{mode}"] = partial(update, mode, targets[mode][1])
    graphs = {name: capture(launch) for name, launch in calls.items()}
    samples = graph_samples(graphs, 24)
    torch.npu.synchronize()
    assert all(tensor.equal(targets[BASELINE][0]) for pair in targets.values() for tensor in pair)
    result["timings_ms"] = {name: median(values) for name, values in samples.items()}
    result["samples_ms"] = samples
    result["paired_savings"] = {}
    for boundary in ("ready", "complete"):
        base = f"{boundary}_{BASELINE}"
        for mode in included:
            if mode != BASELINE:
                name = f"{boundary}_{mode}"
                result["paired_savings"][name] = savings_between(samples, base, name)
        if "deferred" in included and "paired" in included:
            label = f"{boundary}_paired_vs_deferred"
            result["paired_savings"][label] = savings_between(samples, f"{boundary}_deferred", f"{boundary}_paired")
        if "late_signals" in included and "paired_signal" in included:
            label = f"{boundary}_paired_vs_two_late_signals"
            result["paired_savings"][label] = savings_between(
                samples, f"{boundary}_late_signals", f"{boundary}_paired_signal",
            )
    print("FLAGOS_FIXPIPE_AB", rank, result["timings_ms"], flush=True)
    publish(out, report)

    if rank == 0:
        for variant in included:
            try:
                result["profiles"][variant] = profile_graph(
                    graphs[f"ready_{variant}"],
                    out.parent / "fixpipe-profile" / variant / "PipeUtilization", "PipeUtilization",
                )
            except (AttributeError, RuntimeError, ValueError) as failure:
                result["profiles"][variant] = {"error": str(failure)}
            publish(out, report)


@torch.inference_mode()
def main(output, suite):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(2)
    assert torch.npu.device_count() == 1
    changes = SUITES[suite]
    variants = tuple(changes)
    binaries = {BASELINE: Path("/shared-scalar/shared-s8.o")}
    binaries.update({mode: Path("/fixpipe-pair") / f"score-{mode}.o" for mode in variants})
    hashes = {mode: sha256(path.read_bytes()).hexdigest() for mode, path in binaries.items()}
    assert hashes[BASELINE] == BASELINE_SHA
    report = {
        "completed": False, "shape": [8192, 32768], "baseline": BASELINE, "binary_sha256": hashes,
        "boundaries": {
            "ready": "after Q and V prepare, completed Attention including existing fallback",
            "complete": "24K cache ready, write and stage last 8K, fold Q, completed Attention",
        },
        "changes": changes,
        "ranks": {},
    }
    for rank in (0, 1):
        run_rank(rank, output, report, binaries, variants)
    report["completed"] = True
    publish(output, report)
    print("FLAGOS_FIXPIPE_AB_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="writeback")
    args = parser.parse_args()
    main(args.result, args.suite)
