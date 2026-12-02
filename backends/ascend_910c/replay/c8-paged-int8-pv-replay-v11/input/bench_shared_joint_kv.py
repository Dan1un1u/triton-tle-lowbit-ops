"""Replay both shared-cache consumers and the rare fallback on true 32K inputs."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import torch_npu

from bench_shared_main_k import PINS, pytorch_reference
from c8_prefill_source import write_prefill
from c8_shared_prefill import C8_PAGE, CONTEXT, DIM, HEADS, KV_HEADS, PAGE, PAGES, SharedNZPrefill
from replay_fallback import Replay, cache, capture, graph_samples, quantize
from replay_guard import error
from test_writeback import cann_calls


def compact_codes(buffer):
    return buffer[:CONTEXT // C8_PAGE].cpu().permute(0, 3, 1, 2, 4).reshape(CONTEXT, KV_HEADS, DIM)


def quantize_channels(tensor):
    x = tensor.cpu().float()
    scale = (x.abs().amax(dim=0) / 127.0).bfloat16()
    safe = torch.where(scale != 0, scale, 1.0).float()
    values = (x / safe).round().clamp(-127, 127).to(torch.int8)
    return values, scale


def reference_arguments(query, kc, vc, s_k, s_v, device):
    head = torch.arange(HEADS) // (HEADS // KV_HEADS)
    product = query.cpu().float() * s_k.float()[head][None, :, :]
    qc, qs = quantize(product)
    q = cache.QuantizedRows(qc.to(device), qs.to(device), DIM, 8)
    ones = torch.ones((PAGES, PAGE, KV_HEADS), dtype=torch.float32, device=device)
    k = cache.QuantizedRows(kc.view(PAGES, PAGE, KV_HEADS, DIM).to(device), ones, DIM, 8)
    values = (vc.float() * s_v.float()).bfloat16()
    v = SimpleNamespace(codes=values.view(PAGES, PAGE, KV_HEADS, DIM).to(device))
    return q, k, v, values


def rank_trial(rank, output, binaries, report, native_q, profile_core):
    replay = Replay(Path("/real-fixtures"), rank, output.parent)
    assert replay.sha == PINS[rank]
    device = replay.q.device
    shared = SharedNZPrefill(replay.module, device, output.parent / f"joint-rank{rank}", binaries)
    kc, s_k = quantize_channels(replay.k)
    vc, s_v = quantize_channels(replay.v)
    scales = (s_k.to(device), s_v.to(device))
    shape = (CONTEXT // C8_PAGE + 1, KV_HEADS, DIM // 32, C8_PAGE, 32)
    packed = tuple(torch.empty(shape, dtype=torch.int8, device=device) for _ in range(2))
    values = (replay.k, replay.v)

    def write():
        return write_prefill(values, scales, packed, 64)

    write()
    assert torch.equal(compact_codes(packed[0]), kc)
    assert torch.equal(compact_codes(packed[1]), vc)
    shared.prepare_value(packed[1], scales[1])
    results = dict(fixture_sha256=replay.sha, k_and_v_write_bitwise=True, checks={}, timing_ms={})
    report["ranks"][str(rank)] = results
    q_force = replay.q.clone()
    q_force[:, 3].mul_(32.0)
    for scenario, query in (("actual", replay.q), ("fallback", q_force)):
        q, k, v, expected_values = reference_arguments(query, kc, vc, s_k, s_v, device)
        v_tiles = expected_values.view(PAGES, PAGE, KV_HEADS, DIM // 16, 16).permute(0, 2, 3, 1, 4)
        assert torch.equal(shared.values_bf16.cpu(), v_tiles)
        for mode in ("f16", "s8"):
            out = torch.empty_like(query)
            assert shared.run(query, packed, scales, CONTEXT, out, mode, observe=True, native_q=native_q) is out
            torch.npu.synchronize()
            qs_error = float((shared.query.scales - q.scales).norm() / q.scales.norm())
            code_error = error(shared.query.codes.float() * shared.query.scales[..., None],
                               q.codes.float() * q.scales[..., None])["complete"]
            assert max(qs_error, code_error) < .01, (scenario, mode, qs_error, code_error)
            target, flags = pytorch_reference(mode)(
                q, k, v, shared.table, shared.ones, CONTEXT, query.dtype,
            )
            checks = error(out, target)
            actual_reject = int((~shared.reject_flags.bool().all(dim=1)).sum())
            reference_reject = int((~flags.bool().all(dim=1)).sum())
            entry = dict(checks, shared_value_bitwise=True, packed_query_relative_l2=code_error,
                         scale_relative_l2=qs_error, rejected=actual_reject, reference_rejected=reference_reject)
            results["checks"][scenario + "_" + mode] = entry
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print("FLAGOS_JOINT_KV_CHECK", rank, scenario, mode, entry, flush=True)
            assert checks["finite"] and checks["complete"] < .01, (rank, scenario, mode, checks)
            if scenario == "fallback":
                assert actual_reject > 0 and reference_reject > 0, (rank, mode)

    ready, update = cann_calls(replay)
    outputs = {
        key: torch.empty_like(replay.q)
        for key in ("s8_core", "s8_all", "s8_fold_and_core", "s8_update_8k")
    }
    shared.prepare_query(replay.q, scales[0], "s8", native_q=native_q)

    def full():
        write()
        return shared.run(replay.q, packed, scales, CONTEXT, outputs["s8_all"], "s8",
                          stage_value=True, native_q=native_q)

    begin = CONTEXT - replay.q.shape[0]
    tail = (values[0][begin:], values[1][begin:])

    def update_last_block():
        write_prefill(tail, scales, packed, 64, begin=begin)
        shared.prepare_value(packed[1], scales[1], begin=begin)
        return shared.run(replay.q, packed, scales, CONTEXT, outputs["s8_update_8k"], "s8", native_q=native_q)

    calls = dict(cann_fp16_ready=ready, cann_fp16_with_8k_cache_update=update, c8_full_write=write,
                 c8_v_expand=partial(shared.prepare_value, packed[1], scales[1]),
                 c8_q_fold=partial(shared.prepare_query, replay.q, scales[0], "s8", native_q=native_q),
                 s8_core=partial(shared.attend, packed, scales, CONTEXT, outputs["s8_core"], "s8"),
                 s8_fold_and_core=partial(shared.run, replay.q, packed, scales, CONTEXT,
                                           outputs["s8_fold_and_core"], "s8", native_q=native_q),
                 s8_all=full, s8_update_8k=update_last_block)
    graphs = {name: capture(call) for name, call in calls.items()}
    samples = graph_samples(graphs, 16)
    torch.npu.synchronize()
    assert all(outputs["s8_core"].equal(result) for result in outputs.values())
    results.update(timing_ms={k: median(v) for k, v in samples.items()}, samples_ms=samples)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("FLAGOS_JOINT_KV_TIMING", rank, results["timing_ms"], flush=True)
    if rank == 0 and profile_core:
        from profile_shared_attention_core import profile_prepared_graphs
        results["profiles"] = profile_prepared_graphs(graphs, output.parent / "attention-profile")
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def main(output, profile_core=False):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(2)
    binaries = {mode: Path("/shared-scalar") / ("shared-" + mode + ".o") for mode in ("f16", "s8")}
    q_binary = Path("/native-q-fold/native-c8-q-fold.o")
    native_q = q_binary.is_file()
    report = {
        "completed": False, "shape": [8192, 32768, 64, 128],
        "boundaries": {
            "s8_core": "from prepared Q and BF16 V scratch to output",
            "s8_fold_and_core": "from BF16 Q and available V scratch to output",
            "s8_all": "whole 32K INT8 KV write, V expansion, Q fold and last 8K/32K attention to output",
            "cann_fp16_with_8k_cache_update": "last 8K BF16-converted FP16 write and last 8K/32K attention to output",
            "s8_update_8k": "24K INT8 history and BF16 V scratch ready; update last 8K and run complete attention",
        },
        "binaries": {k: sha256(path.read_bytes()).hexdigest() for k, path in binaries.items()},
        "native_q_binary": sha256(q_binary.read_bytes()).hexdigest() if native_q else None,
        "ranks": {},
    }
    for rank in range(2):
        rank_trial(rank, output, binaries, report, native_q, profile_core)
    if profile_core:
        assert report["ranks"]["0"]["profiles"], "Requested profiling did not run"
    report["completed"] = True
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile-core", action="store_true")
    args = parser.parse_args()
    main(args.output, args.profile_core)
