"""Run inside the archived 910C tail-replay environment, on one visible die."""
import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401 - register NPU backend

from bench_c8_probability_order import MID, MID_PINS, counter_case, middle, mid_context_cann_calls
from bench_paired_fixpipe import BASELINE_SHA, savings_between, verify
from bench_shared_joint_kv import quantize_channels, reference_arguments
from bench_shared_main_k import PINS, pytorch_reference
from c8_prefill_source import write_prefill
from c8_shared_prefill import C8_PAGE, CONTEXT, DIM, KV_HEADS, QUERY, SharedNZPrefill
from replay_fallback import Replay, capture, graph_samples
from replay_guard import error
from test_writeback import cann_calls


def trial(rank, context, replay, shared, output, vector_counters):
    fixture = middle(rank) if context == MID else replay
    assert fixture.sha == (MID_PINS if context == MID else PINS)[rank]
    q, k, v = fixture.q, fixture.k, fixture.v
    shape = (CONTEXT // C8_PAGE + 1, KV_HEADS, DIM // 32, C8_PAGE, 32)
    packed = tuple(torch.empty(shape, device=q.device, dtype=torch.int8) for _ in range(2))
    kc, sk = quantize_channels(k)
    vc, sv = quantize_channels(v)
    scales = sk.to(q.device), sv.to(q.device)
    padding = torch.zeros((CONTEXT - context, KV_HEADS, DIM), dtype=torch.int8)
    kc, vc = torch.cat((kc, padding)), torch.cat((vc, padding))
    write_prefill((k, v), scales, packed, 64)
    shared.prepare_value(packed[1], scales[1], context=context)

    checks = {}
    for case, force in (("normal", False), ("forced_fallback", True)):
        proof = verify(fixture, shared, packed, scales, kc, vc, ("candidate",), force=force, context=context)
        checks[case] = proof
        for arm, result in proof.items():
            if not (result["finite"] and result["complete"] < 0.01 and result["flags_equal"]
                    and result["rejected"] == result["reference_rejected"]):
                raise ValueError((rank, context, case, arm, result))

    # Both graphs must return a valid result, even for a non-bitwise optimization.
    shared.prepare_query(q, scales[0], "s8", native_q=True)
    begin = context - QUERY

    def complete(mode, out):
        write_prefill((k[begin:], v[begin:]), scales, packed, 64, begin=begin)
        shared.prepare_value(packed[1], scales[1], context=context, begin=begin)
        return shared.run(q, packed, scales, context, out, mode, native_q=True)

    outputs, calls = {}, {}
    for arm in ("s8", "candidate"):
        ready = outputs["ready_" + arm] = torch.empty_like(q)
        full = outputs["complete_" + arm] = torch.empty_like(q)
        calls["ready_" + arm] = partial(shared.attend, packed, scales, context, ready, arm)
        calls["complete_" + arm] = partial(complete, arm, full)
    vendor = mid_context_cann_calls(fixture, replay.slots.dtype) if context == MID else cann_calls(replay)
    calls["ready_cann"], calls["complete_cann"] = vendor
    graphs = {name: capture(call) for name, call in calls.items()}
    samples = graph_samples(graphs, 24)
    torch.npu.synchronize()
    ref_q, ref_k, ref_v, _ = reference_arguments(q, kc, vc, sk.cpu(), sv.cpu(), q.device)
    expected, _ = pytorch_reference("s8")(ref_q, ref_k, ref_v, shared.table, shared.ones, context, q.dtype)
    graph_checks = {name: error(result, expected) for name, result in outputs.items()}
    if not all(r["finite"] and r["complete"] < 0.01 for r in graph_checks.values()):
        raise ValueError((rank, context, "graph", graph_checks))
    timings = {key: median(seq) for key, seq in samples.items()}
    savings = {}
    for boundary in ("ready", "complete"):
        key = boundary + "_candidate"
        savings[boundary] = savings_between(samples, boundary + "_s8", key)
        savings[boundary]["vs_cann"] = timings[boundary + "_cann"] / timings[key]
    print(rank, context, timings, savings, flush=True)
    record = dict(fixture_sha256=fixture.sha, checks=checks, graph_checks=graph_checks,
                  timings_ms=timings, samples_ms=samples, paired_savings=savings)
    if rank == 0:
        record["profiles"] = {}
        for arm in ("s8", "candidate"):
            folder = output.parent / "profiles" / str(context) / arm
            record["profiles"][arm] = {
                metric: counter_case(graphs["ready_" + arm], folder / metric, metric)
                for metric in ("PipeUtilization", "MemoryAccess")
            }
            if vector_counters:
                # Some CANN versions omit AIV counters when a graph is replayed.
                # Collect the same ready call separately, outside the measured graphs.
                record["profiles"][arm]["direct_vector"] = counter_case(
                    calls["ready_" + arm], folder / "direct_vector", "PipeUtilization")
    return record


@torch.inference_mode()
def main(output, board, candidate_sha, vector_counters):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(2)
    assert torch.npu.device_count() == 1
    binaries = {"s8": Path("/shared-scalar/shared-s8.o"), "candidate": Path("/variant/shared-s8.o")}
    expected = {"s8": BASELINE_SHA, "candidate": candidate_sha}
    report = dict(completed=False, board=board, die=2 * board, layer=2, query_tokens=QUERY,
                  rounds=24, binary_sha256=expected, ranks={})
    for rank in (0, 1):
        replay = Replay(Path("/real-fixtures"), rank, output.parent)
        shared = SharedNZPrefill(replay.module, replay.q.device, output.parent / f"rank-{rank}", binaries)
        if shared.binary_ids != expected:
            raise ValueError(shared.binary_ids)
        report["ranks"][rank] = {}
        for context in (CONTEXT, MID):
            report["ranks"][rank][context] = trial(rank, context, replay, shared, output, vector_counters)
            output.write_text(json.dumps(report, indent=2) + "\n")
    report["completed"] = True
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("board", type=int)
    parser.add_argument("candidate_sha")
    parser.add_argument("--vector-counters", action="store_true")
    args = parser.parse_args()
    main(args.output, args.board, args.candidate_sha, args.vector_counters)
