"""Measure the half-width QK handoff on the complete frozen prefill."""

import argparse
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch_npu
from triton.compiler.compiler import CompiledKernel

from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend_carried, cache, vllm_ascend
from quant_attention.reference import relative_l2
from reference_narrow import reference
from score_probe import ObservedPrefix
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_paired import counters
from verify_prefix import setup


MEASURED_PREFIX = "22909e660e5c46f658a5cd680e23877964123ada1d5caff0526ee001a2f8dee2"


class LinkedPrefix:
    def __init__(self, original, object_file, result):
        self.original = original
        self.binary_id = digest(object_file)
        self.binary_path = result / "narrow_linked.npubin"
        self.binary_path.write_bytes(object_file.read_bytes())
        self.binary = None
        self.launches = 0

    def __getitem__(self, grid):
        def launch(*args, **options):
            if self.binary is None:
                compiled = self.original.warmup(*args, grid=grid, **options)
                assert digest_bytes(compiled.asm["npubin"]) == MEASURED_PREFIX
                files = {k: p for k, p in compiled.metadata_group.items() if k.endswith(".json")}
                files[self.binary_path.name] = str(self.binary_path)
                self.binary = CompiledKernel(compiled.src, files, self.binary_id)
            self.binary[grid](*args)
            self.launches += 1
        return launch


def digest_bytes(data):
    from hashlib import sha256
    return sha256(data).hexdigest()


def run(result, report, snapshot, dtype, linked):
    (q, k, v), (table, lengths, offsets, slots), scales, (k_page, v_page), storage, (q8, kc, vc) = setup(snapshot, dtype)
    start = KEYS - QUERY
    trial = {"checks": {}, "profiles": {}}
    report["trials"][str(dtype)] = trial
    graphs = {}
    for boundary, payload in (("ready", q8.scales), ("update", q)):
        print("FLAGOS_NARROW_QK_BOUNDARY", str(dtype), boundary, flush=True)
        wide, narrow, fallback = (torch.empty_like(q) for _ in range(3))
        options = {"value_head_scales": scales, "pv_int8": False, "running_max": True, "paired_pv": True}

        def entry(output, carry, boundary=boundary):
            if boundary == "ready":
                return attention.low_bit_paged_attention(
                    q8, kc, vc, table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                    block_queries=64, block_keys=PAGE, output_dtype=dtype, out=output, carry_pv=carry, **options,
                )
            return vllm_ascend.forward_reserved_paged(
                q, k[start:], v[start:], storage, table, lengths, offsets, slots[start:], output,
                num_actual_tokens=QUERY, max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE, bits=8,
                carry_pv=carry, **options,
            )

        calls = {"wide": partial(entry, wide, True), "narrow": partial(entry, narrow, True)}
        wide_graph = capture(calls["wide"])
        hot_graph = capture(partial(entry, fallback, False))
        seen = []
        observer = ObservedPrefix(attention_ascend_carried.check_prefix_mass, lambda mask, *_: seen.append(mask))
        with patch.object(attention_ascend_carried, "token_prefill_carried", linked):
            with patch.object(attention_ascend_carried, "check_prefix_mass", observer):
                begin = linked.launches
                narrow_graph = capture(calls["narrow"])
                assert linked.launches >= begin + 4
                captured_flags = seen[-1]
        wide_graph()
        narrow_graph()
        torch.npu.synchronize()
        expected, flags = reference(q8, kc, vc, table, scales, KEYS, dtype)
        assert torch.equal(flags, captured_flags) and flags.all().item()
        l2 = relative_l2(narrow, expected)
        wide_l2 = relative_l2(narrow, wide)
        assert torch.isfinite(narrow).all().item() and l2 < 0.01
        cold = narrow.clone()

        hot = ((slice(0, 64), slice(0, 2)), (slice(64, 128), slice(8, 10)))
        initial = [payload[i].clone() for i in hot]
        for i, value in zip(hot, initial):
            payload[i].copy_(value * 128)
        hot_graph()
        narrow_graph()
        torch.npu.synchronize()
        q_current = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        hot_ref, hot_flags = reference(q_current, kc, vc, table, scales, KEYS, dtype)
        rejected = int((~hot_flags.bool().all(-1)).sum().item())
        assert torch.equal(captured_flags, hot_flags) and rejected == 2
        assert all(torch.equal(narrow[i], fallback[i]) for i in hot)
        hot_l2 = relative_l2(narrow, hot_ref)
        assert torch.isfinite(narrow).all().item() and hot_l2 < 0.01
        for i, value in zip(hot, initial):
            payload[i].copy_(value)
        narrow_graph()
        torch.npu.synchronize()
        assert torch.equal(narrow, cold) and torch.equal(captured_flags, flags)
        trial["checks"][boundary] = {
            "shape": list(narrow.shape), "relative_l2": l2, "mixed_relative_l2": hot_l2,
            "relative_l2_vs_wide": wide_l2, "rejected_tiles": rejected,
            "fallback_exact": True, "same_graph_restored": True,
        }
        graphs["wide_" + boundary] = wide_graph
        graphs["narrow_" + boundary] = narrow_graph
        if boundary == "ready":
            ready_profile = calls
        publish(result, report, "narrow_correctness", {"dtype": str(dtype), "boundary": boundary, **trial["checks"][boundary]})

    if dtype == torch.float16:
        vendor = control.cann_fp16([table], {"tables_ptr": 0}, (q, k_page, v_page))

        def vendor_update():
            torch_npu._npu_reshape_and_cache(
                key=k[start:], value=v[start:], key_cache=k_page, value_cache=v_page,
                slot_indices=slots[start:],
            )
            return vendor()

        graphs["cann_fp16_ready"] = capture(vendor)
        graphs["cann_fp16_update"] = capture(vendor_update)
    trial["samples_ms"] = timed_arms(graphs, rounds=16)
    trial["median_ms"] = {k: median(v) for k, v in trial["samples_ms"].items()}
    publish(result, report, "narrow_latency", {"dtype": str(dtype), **trial["median_ms"]})

    if dtype == torch.float16:
        for name in ("wide", "narrow"):
            with patch.object(
                attention_ascend_carried, "token_prefill_carried", linked if name == "narrow" else linked.original,
            ):
                entry = ready_profile[name]
                trial["profiles"][name] = {}
                for metric in ("MemoryAccess", "PipeUtilization"):
                    trial["profiles"][name][metric] = counters(result / (name + "-" + metric), entry, metric, 12)
        publish(result, report, "narrow_profile", {"dtype": str(dtype)})
    trial["completed"] = True
    publish(result, report, "narrow_completed", {"dtype": str(dtype)})


@torch.inference_mode()
def main(args):
    args.out.mkdir()
    torch.npu.set_device(0)
    report = {
        "device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA,
        "baseline_prefix_binary_sha256": MEASURED_PREFIX, "narrow_prefix_binary_sha256": digest(args.binary),
        "source_sha256": digest(Path(__file__)), "trials": {},
    }
    linked = LinkedPrefix(attention_ascend_carried.token_prefill_carried, args.binary, args.out)
    for dtype in (torch.float16, torch.bfloat16):
        run(args.out, report, args.snapshot, dtype, linked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path("/fixture/replay-inputs.pt"))
    parser.add_argument("--binary", type=Path, required=True)
    main(parser.parse_args())
