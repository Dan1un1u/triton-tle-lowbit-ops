"""Compare masked and dense logical preparation through the same Attention entry."""
import argparse
import csv
from decimal import Decimal
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch_npu

import prepare_dense_logical_pages as dense_preparation
import verify_kv_head_dispatch_full as support
from verify_input_reduction import reference as quantize_reference


SHIFTS = {"compact": 0, "masked_pool": 257, "dense_pool": 257}
PHYSICAL = {"compact": 256, "masked_pool": 768, "dense_pool": 768}


def graph_timeline(root, sampled):
    path = root / sampled["csv"]
    assert support.digest(path) == sampled["sha256"]
    with path.open(newline="") as data:
        events = list(csv.DictReader(data))
    start_key = next(key for key in events[0] if key.lower().startswith("start time"))
    events.sort(key=lambda row: Decimal(row[start_key]))
    assert len(events) % 3 == 0 and events
    stride = len(events) // 3
    repeats = [events[start:start + stride] for start in range(0, len(events), stride)]
    signatures = [[event["Name"] for event in repeat] for repeat in repeats]
    assert signatures[0] == signatures[1] == signatures[2], signatures
    intervals, spans, gaps = [], [], []
    for repeat in repeats:
        origin = Decimal(repeat[0][start_key])
        end = Decimal(0)
        interval = []
        gap = Decimal(0)
        for event in repeat:
            start = Decimal(event[start_key]) - origin
            duration = Decimal(event["Duration(us)"])
            gap += max(Decimal(0), start - end)
            end = max(end, start + duration)
            interval.append({"name": event["Name"], "start_us": float(start), "duration_us": float(duration)})
        spans.append(float(end))
        gaps.append(float(gap))
        intervals.append(interval)
    return {"replays": intervals, "span_median_us": median(spans), "positive_gap_median_us": median(gaps)}


def run_dtype(args, report, module, dtype):
    (q, k, v), (table, lengths, offsets, slots), scales, _, storage, (q8, kc, vc) = support.setup(args.fixture, dtype)
    count, keys, page = support.QUERY, support.KEYS, support.PAGE
    start = keys - count
    run_dir = args.output / str(dtype)
    run_dir.mkdir()
    query_quantizer = support.NativeQueryQuantizer(dtype, run_dir)
    append = partial(support.append_joint, query_quantizer)
    binary = support.mixed_object(dtype)
    selector = partial(support.entry_with_width, module.npu_paired_paged_prefill, support.TILES, True)
    memories, tables, caches, locations, links = {}, {}, {}, {}, {}
    for arm, shift in SHIFTS.items():
        resident = torch.empty((2, PHYSICAL[arm], *storage.shape[2:]), dtype=dtype, device=q.device)
        resident[:, shift:shift + PHYSICAL["compact"]].copy_(storage)
        memories[arm] = resident
        tables[arm] = table + shift
        caches[arm] = tuple(support.cache.view_reserved_kv_page(f, 8) for f in resident)
        locations[arm] = slots + shift * page
        directory = run_dir / arm
        directory.mkdir()
        links[arm] = support.LinkedPrefix(support.CanonicalSource(), binary, directory)

    original_table = table.clone()
    options = dict(pv_int8=False, running_max=True, paired_pv=True, carry_pv=True, value_head_scales=scales)
    stage = {"checks": {}, "profiles": {}, "binary_sha256": support.digest(binary)}
    report["trials"][str(dtype)] = stage
    graph_timings = {}
    # These caller-owned buffers must remain live while either capture is replayed.
    boundary_outputs = {boundary: {arm: torch.empty_like(q) for arm in SHIFTS}
                        for boundary in ("ready", "update")}
    captured_flags = {}
    direct_hits = 0
    dense_hits = 0

    def keep_original_pages(query, key, value, pages, sequence_lengths, max_context):
        nonlocal direct_hits
        assert key.codes.shape[0] == PHYSICAL["dense_pool"] and key.bits == value.bits == query.bits == 8
        assert max_context == keys and pages.shape == table.shape and sequence_lengths.shape == (1,)
        direct_hits += 1
        return query, key, value, pages

    def prepare_dense(key, *args):
        nonlocal dense_hits
        assert key.codes.shape[0] == PHYSICAL["dense_pool"]
        dense_hits += 1
        return dense_preparation.run(key, *args)

    def moved_table():
        valid = (table >= 0) & (table < PHYSICAL["compact"])
        for arm, shift in SHIFTS.items():
            mapped = torch.where(valid, table + shift, torch.where(table < 0, table, PHYSICAL[arm]))
            tables[arm].copy_(mapped)

    for boundary in ("ready", "update"):
        outputs = boundary_outputs[boundary]

        def invoke_boundary(arm, boundary, dst):
            if boundary == "ready":
                return support.attention.low_bit_paged_attention(
                    q8, *caches[arm], tables[arm], lengths, offsets,
                    max_query_len=count, max_seq_len=keys, block_queries=64, block_keys=page,
                    output_dtype=dtype, out=dst, **options)
            with patch.object(support.cache, "quantize_qkv_to_paged", append):
                return support.vllm_ascend.forward_reserved_paged(
                    q, k[start:], v[start:], memories[arm], tables[arm], lengths, offsets,
                    locations[arm][start:], dst, num_actual_tokens=count, max_query_len=count,
                    max_seq_len=keys, scale=support.SCALE, bits=8, **options)

        def invoke(arm, boundary, dst):
            if arm == "dense_pool":
                with (patch.object(support.cache, "materialize_active_kv", keep_original_pages),
                      patch.object(module, "prepare_logical_pages", prepare_dense)):
                    return invoke_boundary(arm, boundary, dst)
            if arm == "masked_pool":
                with patch.object(support.cache, "materialize_active_kv", keep_original_pages):
                    return invoke_boundary(arm, boundary, dst)
            return invoke_boundary(arm, boundary, dst)

        graphs = {}
        for arm in SHIFTS:
            fn = partial(invoke, arm, boundary, outputs[arm])
            before, dense_before = direct_hits, dense_hits
            with support.selected(selector):
                graphs[arm] = support.observe_fused_flags(fn, links[arm], module, 1)
            assert (direct_hits > before) == (arm != "compact")
            assert (dense_hits > dense_before) == (arm == "dense_pool")
        check_results = {}
        saved = None
        position = (slice(0, 25 * 64), slice(0, 2))
        payload = q8.scales if boundary == "ready" else q
        original = payload[position].clone()
        for case in ("nominal", "permuted_pages", "absent_and_invalid_pages",
                     "twenty_five_rejections", "shorter_sequence", "restored_same_graph"):
            table.copy_(original_table)
            payload[position].copy_(original)
            length = keys
            if case == "permuted_pages":
                table[0, 7:10].copy_(original_table[0, 7:10].flip(0))
            elif case == "absent_and_invalid_pages":
                table[0, 7] = -1
                table[0, 8] = PHYSICAL["compact"]
                table[0, 255] = -1
            elif case == "twenty_five_rejections":
                payload[position].mul_(1024)
            elif case == "shorter_sequence":
                length -= 2 * page
            lengths[0] = length
            moved_table()
            for replay, _ in graphs.values():
                replay()
            torch.npu.synchronize()

            if boundary == "ready":
                q_ref = q8
            else:
                codes, query_scales = quantize_reference(q)
                q_ref = support.cache.QuantizedRows(codes.to(q.device), query_scales.to(q.device), 128, 8)
            captured_reference, flags = support.causal_reference(q_ref, kc, vc, table, scales, length, dtype)
            errors = {arm: support.compare(out, captured_reference, graphs[arm][1], flags)
                      for arm, out in outputs.items()}
            assert all(torch.equal(outputs["compact"], out) for out in outputs.values()), (dtype, boundary, case)
            rejected = int((~flags.bool().all(dim=-1)).sum().item())
            assert rejected == (25 if case == "twenty_five_rejections" else 0), (dtype, boundary, rejected)
            if case == "nominal":
                saved = outputs["compact"].clone()
            elif case == "restored_same_graph":
                assert torch.equal(outputs["compact"], saved)
            for arm, shift in SHIFTS.items():
                resident = memories[arm][:, shift:shift + PHYSICAL["compact"]]
                assert torch.equal(resident.view(torch.uint8), memories["compact"].view(torch.uint8))
            check_results[case] = {"relative_l2": errors, "rejected": rejected,
                                   "output_exact": True, "cache_exact": True}
            support.publish(args.output, report, "logical_page_entry_checked",
                            {"dtype": str(dtype), "boundary": boundary, "case": case, "error": errors})
        stage["checks"][boundary] = check_results
        graph_timings.update({f"{arm}_{boundary}": replay for arm, (replay, _) in graphs.items()})
        captured_flags.update({f"{arm}_{boundary}": flags for arm, (_, flags) in graphs.items()})

    assert len(boundary_outputs) == 2 and len(captured_flags) == len(graph_timings)
    for name, replay in graph_timings.items():
        print("FLAGOS_PAGE_REPLAY_WARMUP", str(dtype), name, flush=True)
        for _ in range(3):
            replay()
            torch.npu.synchronize()
    stage["samples_ms"] = support.timed_arms(graph_timings, rounds=24)
    stage["median_ms"] = {arm: median(sample) for arm, sample in stage["samples_ms"].items()}
    stage["original_pages_dispatches"] = direct_hits
    stage["dense_page_dispatches"] = dense_hits
    if dtype == torch.float16:
        for name, replay in graph_timings.items():
            prof = support.profile(run_dir / name, replay, "PipeUtilization")
            prof["device_timeline"] = graph_timeline(run_dir, prof)
            materializers = [key for key in prof["groups"] if key.startswith("_materialize_kv_pages")]
            assert not materializers, (name, materializers)
            stage["profiles"][name] = prof
    stage["completed"] = True
    support.publish(args.output, report, "logical_page_entry_completed",
                    {"dtype": str(dtype), "median_ms": stage["median_ms"]})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    assert support.digest(args.fixture) == support.FIXTURE_SHA
    module = support.load_entry(Path("/result/attention_logical_entry.py"), "logical")
    report = {"fixture_sha256": support.FIXTURE_SHA, "device": torch.npu.get_device_name(),
              "physical_pages": PHYSICAL, "entry_sha256": support.digest(Path(module.__file__)),
              "dense_prepare_sha256": support.digest(Path(dense_preparation.__file__)), "trials": {}}
    for dtype in (torch.bfloat16, torch.float16):
        run_dtype(args, report, module, dtype)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
