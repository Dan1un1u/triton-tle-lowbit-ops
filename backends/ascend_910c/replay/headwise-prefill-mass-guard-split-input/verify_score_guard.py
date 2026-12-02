"""Verify prefix-mass gating with mixed Q tiles on one ACLGraph."""

import argparse
from dataclasses import replace
from functools import partial
import importlib.util
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import torch_npu

from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend, attention_ascend_carried, attention_ascend_pairs, cache, vllm_ascend
from quant_attention.reference import relative_l2
from reference_score_guard import reference
from score_probe import ObservedPrefix
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_paired import counters
from verify_prefix import setup


def load_previous(module_name):
    source = Path("/previous/quant_attention") / (module_name + ".py")
    spec = importlib.util.spec_from_file_location("quant_attention._previous_" + module_name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def verify_existing(inputs, previous_pair, previous_ascend):
    q, k, v, table, lengths, offsets, scales, dtype = inputs
    expected = torch.empty_like(q.codes, dtype=dtype)
    actual = torch.empty_like(expected)
    args = (q, k, v, table, lengths, offsets, QUERY, KEYS)
    previous_pair.npu_paired_paged_prefill(*args, expected, value_head_scales=scales, workspace_tiles=32)
    attention_ascend_pairs.npu_paired_paged_prefill(*args, actual, value_head_scales=scales, workspace_tiles=32)
    assert torch.isfinite(actual).all().item() and torch.equal(expected, actual)
    previous_ascend.npu_paged_prefill(*args, expected, value_head_scales=scales)
    attention_ascend.npu_paged_prefill(*args, actual, value_head_scales=scales)
    assert torch.isfinite(actual).all().item() and torch.equal(expected, actual)
    short = replace(q, codes=q.codes[:64], scales=q.scales[:64])
    rows = table.new_tensor([0, 64])
    seq = table.new_tensor([448])
    args = (short, k, v, table[:, :4].contiguous(), seq, rows, 64, 448)
    before, after = torch.empty_like(expected[:64]), torch.empty_like(actual[:64])
    previous_ascend.npu_paged_prefill(*args, before, value_head_scales=scales, log2=True)
    attention_ascend.npu_paged_prefill(*args, after, value_head_scales=scales, log2=True)
    assert torch.isfinite(after).all().item() and torch.equal(before, after)
    return {"fp16_pair_equal": actual.numel(), "int8_equal": actual.numel(), "log2_short_equal": after.numel()}


def probe_edges(q, k, v, table, scales, dtype):
    checked = {}
    for name, count, length, missing, underflow in (
        ("no_prefix", 63, 91, (), False),
        ("missing_prefix_pages", 64, 1536, (0, 3), False),
        ("only_causal_tail_mapped", 64, 768, (0, 1, 2, 3), True),
        ("low_mass_prefix", 64, 768, (), True),
    ):
        short = replace(q, codes=q.codes[:count], scales=q.scales[:count])
        key = k
        if underflow:
            short = replace(short, codes=torch.ones_like(short.codes), scales=torch.ones_like(short.scales))
            key = replace(k, codes=torch.full_like(k.codes, -127), scales=torch.ones_like(k.scales))
        tiles = table[:, : (length + PAGE - 1) // PAGE].contiguous().clone()
        for page in missing:
            tiles[0, page] = -1
        output = torch.empty_like(short.codes, dtype=dtype)
        observed = []
        tracer = ObservedPrefix(attention_ascend_carried.check_prefix_mass,
                                lambda flags, *_: observed.append(flags))
        with patch.object(attention_ascend_carried, "check_prefix_mass", tracer):
            attention_ascend_pairs.npu_paired_paged_prefill(
                short, key, v, tiles, table.new_tensor([length]), table.new_tensor([0, count]), count, length, output,
                value_head_scales=scales, workspace_tiles=32, carry_pv=True,
            )
        target, flags = reference(short, key, v, tiles, scales, length, dtype)
        assert torch.equal(observed[-1], flags)
        error = relative_l2(output, target)
        assert torch.isfinite(output).all().item() and error < 0.01, (name, error)
        checked[name] = {"relative_l2": error, "rejected_tiles": int((~flags.bool().all(-1)).sum().item())}
    return checked


def run(out, report, snapshot, dtype, previous_pair, previous_ascend):
    (q, k, v), (table, lengths, offsets, slots), scales, (k_page, v_page), storage, (q8, kc, vc) = setup(snapshot, dtype)
    prefix = KEYS - QUERY
    extra_pages = int(dtype == torch.bfloat16)
    active_k, active_v, active_table = kc, vc, table
    if extra_pages:
        storage = torch.cat((storage, torch.zeros_like(storage[:, :extra_pages])), dim=1)
        kc, vc = (cache.view_reserved_kv_page(item, 8) for item in storage)
        kc.scales[-extra_pages:].fill_(float("inf"))
        _, active_k, active_v, active_table = cache.materialize_active_kv(q8, kc, vc, table, lengths, KEYS)
    trial = {"extra_physical_pages": extra_pages, "checks": {}, "profiles": {}}
    report["trials"][str(dtype)] = trial
    graph_map, outputs = {}, []
    ready_launch = None
    for boundary, payload in (("ready", q8.scales), ("update", q)):
        print("FLAGOS_GUARD_BOUNDARY", str(dtype), boundary, flush=True)
        old, new = torch.empty_like(q), torch.empty_like(q)
        outputs.append((old, new))
        opts = dict(value_head_scales=scales, pv_int8=False, running_max=True, paired_pv=True)

        def entry(carry_pv, output):
            if boundary == "ready":
                return attention.low_bit_paged_attention(
                    q8, kc, vc, table, lengths, offsets,
                    max_query_len=QUERY, max_seq_len=KEYS, block_queries=64, block_keys=PAGE,
                    output_dtype=dtype, out=output, carry_pv=carry_pv, **opts,
                )
            return vllm_ascend.forward_reserved_paged(
                q, k[prefix:], v[prefix:], storage,
                table, lengths, offsets, slots[prefix:], output, num_actual_tokens=QUERY,
                max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE, bits=8, carry_pv=carry_pv, **opts,
            )

        old_call = partial(entry, False, old)
        new_call = partial(entry, True, new)
        old_call()
        seen = []
        observer = ObservedPrefix(attention_ascend_carried.check_prefix_mass, lambda flags, *_: seen.append(flags))
        with patch.object(attention_ascend_carried, "check_prefix_mass", observer):
            new_call()
            actual_flags = seen[-1].clone()
            guarded_graph = capture(new_call)
            graph_flags = seen[-1]
        expected, flags = reference(q8, kc, vc, table, scales, KEYS, dtype)
        assert torch.equal(actual_flags, flags) and flags.all().item()
        low_error = relative_l2(new, expected)
        assert torch.isfinite(new).all().item() and low_error < 0.01, (dtype, boundary, low_error)
        prefix_result = new.clone()
        baseline_graph = capture(old_call)
        new.fill_(float("nan"))
        guarded_graph()
        torch.npu.synchronize()
        assert torch.equal(new, prefix_result)

        hot = ((slice(0, 64), slice(0, 2)), (slice(64, 128), slice(8, 10)))
        saved = [payload[index].clone() for index in hot]
        for index, before in zip(hot, saved):
            payload[index].copy_(before * 128)
        current_q = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        baseline_graph()
        guarded_graph()
        torch.npu.synchronize()
        high_expected, high_flags = reference(current_q, kc, vc, table, scales, KEYS, dtype)
        assert torch.equal(graph_flags, high_flags)
        rejected = ~high_flags.bool().all(-1)
        assert int(rejected.sum().item()) == 2, (dtype, boundary, rejected.nonzero())
        assert torch.isfinite(new).all().item() and all(torch.equal(new[index], old[index]) for index in hot)
        high_error = relative_l2(new, high_expected)
        assert high_error < 0.01, (dtype, boundary, high_error)
        trial["checks"][boundary] = {
            "fast_l2": low_error, "mixed_l2": high_error,
            "rejected_tiles": int(rejected.sum().item()), "tiles": rejected.numel(),
            "rejected_tiles_match_original": True, "shape": list(new.shape),
        }
        for index, before in zip(hot, saved):
            payload[index].copy_(before)
        new.fill_(float("nan"))
        guarded_graph()
        torch.npu.synchronize()
        assert torch.equal(new, prefix_result)
        assert torch.equal(graph_flags, flags)
        trial["checks"][boundary]["same_graph_restored_fast_output"] = True
        graph_map["paired_" + boundary] = baseline_graph
        graph_map["guarded_" + boundary] = guarded_graph
        if boundary == "ready":
            ready_launch = partial(
                attention.low_bit_paged_attention, q8, kc, vc, table, lengths, offsets,
                max_query_len=QUERY, max_seq_len=KEYS, block_queries=64, block_keys=PAGE,
                output_dtype=dtype, out=new, carry_pv=True, **opts,
            )
        publish(out, report, "guarded_correctness", {"dtype": str(dtype), "boundary": boundary, **trial["checks"][boundary]})

    if dtype == torch.float16:
        vendor = control.cann_fp16([table], {"tables_ptr": 0}, (q, k_page, v_page))

        def vendor_update():
            torch_npu._npu_reshape_and_cache(
                key=k[prefix:], value=v[prefix:], key_cache=k_page, value_cache=v_page, slot_indices=slots[prefix:],
            )
            return vendor()

        graph_map["cann_fp16_ready"] = capture(vendor)
        graph_map["cann_fp16_update"] = capture(vendor_update)
    samples = timed_arms(graph_map, rounds=16)
    trial["samples_ms"] = samples
    trial["median_ms"] = {name: median(values) for name, values in samples.items()}
    publish(out, report, "guarded_latency", {"dtype": str(dtype), **trial["median_ms"]})
    del graph_map, outputs
    if dtype == torch.float16:
        trial["edges"] = probe_edges(q8, kc, vc, table, scales, dtype)
        for metric in ("PipeUtilization", "MemoryAccess"):
            trial["profiles"][metric] = counters(out / metric, ready_launch, metric, 12)
            publish(out, report, "guarded_profile", {"metric": metric})
    else:
        inputs = (q8, active_k, active_v, active_table, lengths, offsets, scales, dtype)
        trial["regression"] = verify_existing(inputs, previous_pair, previous_ascend)
    trial["completed"] = True
    publish(out, report, "guarded_finished", {"dtype": str(dtype)})


@torch.inference_mode()
def main(out, snapshot):
    out.mkdir()
    torch.npu.set_device(0)
    report = {
        "device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA, "trials": {},
        "source_sha256": {Path(m.__file__).name: digest(Path(m.__file__)) for m in
                          (attention, attention_ascend, attention_ascend_carried, attention_ascend_pairs, vllm_ascend)},
    }
    previous_pair, previous_ascend = (load_previous(name) for name in ("attention_ascend_pairs", "attention_ascend"))
    for dtype in (torch.float16, torch.bfloat16):
        run(out, report, snapshot, dtype, previous_pair, previous_ascend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path("/fixture/replay-inputs.pt"))
    args = parser.parse_args()
    main(args.out, args.snapshot)
