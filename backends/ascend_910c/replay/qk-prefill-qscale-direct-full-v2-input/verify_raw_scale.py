"""Verify direct Q scale loading and the packed fallback on the complete prefill."""
import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import torch_npu

from guard_query_direct import check_causal_mass as check_direct_mass
from guard_qscale_direct import check_causal_mass as check_raw_mass
from pack_scales_by_block import BlockScaleLaunch
from pack_prefix_scale import PackedKPrefix
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend_carried as carried, attention_ascend_pairs as pairs, cache, vllm_ascend
from quant_attention.attention_ascend import pack_query
from query_direct_support import pack_query_scales
from reference_causal_pair import reference as causal_reference
from run_vendor_full import profile
from verify_half_prob_full import capture_observed
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_prefix import setup
from verify_scale_slots import compare, write_pages


ARMS = ("control", "blocked", "raw")
CONTROL = Path("/query-tile/query-direct.o")
RAW = Path("/scale-direct/qscale-direct.o")
BINARIES = {"control": CONTROL, "blocked": CONTROL, "raw": RAW}
CONTROL_SHA = "89985b83838ab1deedfdc603b42a227ff6d0aafc03afd4b1263499e0d3230fb7"
RAW_SHA = "38ebcfd1a2be96e1b14662e8699f5858cdc2da9b368e866ef45fb55e49ee869c"
ENTRIES = {"control": Path("/result/attention_query_direct.py"), "raw": Path("/result/attention_qscale_direct.py")}


def load_entry(arm):
    spec = spec_from_file_location(f"quant_attention._causal_tail_{arm}", ENTRIES[arm])
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def selected(arm, entries):
    entry, mass = (entries["raw"], check_raw_mass) if arm == "raw" else (entries["control"], check_direct_mass)
    layout = patch.object(entry, "pack_query_scales", BlockScaleLaunch()) if arm == "blocked" else nullcontext()
    with (patch.object(pairs, "npu_paired_paged_prefill", entry.npu_paired_paged_prefill),
          patch.object(carried, "check_prefix_mass", mass), layout):
        yield


def verify_scale_layout(q, offsets):
    tokens, heads, width = q.codes.shape
    tiles, groups = tokens // 64, heads // 2
    assert width == 128 and tokens % 64 == 0
    shape = (tiles * groups, 128)
    packed_codes = torch.empty((*shape, width), dtype=torch.int8, device=q.codes.device)
    expected_scales = torch.empty(shape, dtype=q.scales.dtype, device=q.codes.device)
    actual_scales = torch.empty_like(expected_scales)
    options = dict(num_warps=4, multibuffer=False)
    pack_query[(tiles, groups, 2)](
        q.codes, q.scales, offsets, packed_codes, expected_scales, tiles, tokens, tokens, heads, **options,
    )
    for packer in (pack_query_scales, BlockScaleLaunch()):
        packer[(tiles, groups)](q.scales, offsets, actual_scales, tiles, tokens, tokens, heads, **options)
        assert torch.equal(actual_scales, expected_scales)
    return actual_scales.numel()


def run_dtype(result, report, fixture, dtype, entries):
    (q, k, v), (table, lengths, offsets, slots), scales, (kp, vp), storage, (q8, kc, vc) = setup(fixture, dtype)
    assert lengths.tolist() == [KEYS] and offsets.tolist() == [0, QUERY]
    begin = KEYS - QUERY
    linked = {}
    for arm, binary in BINARIES.items():
        link_dir = result / (str(dtype) + "-" + arm)
        link_dir.mkdir()
        linked[arm] = PackedKPrefix(carried.token_prefill_carried, binary, link_dir)
    options = dict(pv_int8=False, running_max=True, paired_pv=True, value_head_scales=scales)

    def entry(dst, boundary):
        if boundary == "ready":
            return attention.low_bit_paged_attention(
                q8, kc, vc, table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                block_queries=64, block_keys=PAGE, output_dtype=dtype, out=dst, carry_pv=True, **options)
        with patch.object(cache, "_write_rows", write_pages):
            return vllm_ascend.forward_reserved_paged(
                q, k[begin:], v[begin:], storage, table, lengths, offsets, slots[begin:], dst,
                num_actual_tokens=QUERY, max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE,
                bits=8, carry_pv=True, **options)

    stage = {"checks": {}, "profiles": {}, "exact_repacked_q_scales": verify_scale_layout(q8, offsets)}
    report["trials"][str(dtype)] = stage
    graphs, profile_calls = {}, {}
    for boundary in ("ready", "update"):
        outputs = {arm: torch.empty_like(q) for arm in BINARIES}
        captured = {}
        for arm, out in outputs.items():
            call = partial(entry, out, boundary)
            with selected(arm, entries):
                captured[arm] = capture_observed(call, linked[arm])
            profile_calls[f"{arm}_{boundary}"] = call
        cases = {}

        def validate(name, qref, required_rejections):
            for replay, _ in captured.values():
                replay()
            torch.npu.synchronize()
            diagnostic = {} if name == "exponent_overflow" else None
            ref, flags = causal_reference(qref, kc, vc, table, scales, KEYS, dtype, diagnostics=diagnostic)
            errors = {arm: compare(output, ref, captured[arm][1], flags) for arm, output in outputs.items()}
            rejected = int((~flags.bool().all(dim=-1)).sum().item())
            assert rejected == required_rejections, (name, rejected)
            for arm in ARMS[1:]:
                assert torch.equal(outputs["control"], outputs[arm]), (dtype, boundary, name, arm)
            cases[name] = {"relative_l2": errors, "exact_across_arms": True, "rejected": rejected}
            if diagnostic is not None:
                assert diagnostic["nonfinite_mass_rows"] > 0
                cases[name].update(diagnostic)

        validate("nominal", q8, required_rejections=0)
        saved_outputs = {arm: out.clone() for arm, out in outputs.items()}
        positions = ((slice(0, 64), slice(0, 2)), (slice(64, 128), slice(8, 10)))
        payload = q8.scales if boundary == "ready" else q
        saved_inputs = [payload[pos].clone() for pos in positions]
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original * 128)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("force_two_rejections", hot, required_rejections=2)
        exact_fallback = all(torch.equal(outputs["control"][pos], outputs[arm][pos])
                             for arm in ARMS[1:] for pos in positions)
        assert exact_fallback
        cases["force_two_rejections"]["rejected_output_exact"] = exact_fallback
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original * 1024)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("exponent_overflow", hot, required_rejections=2)
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original)

        if boundary == "ready":
            original_pages = table[0, 7:9].clone()
            assert original_pages[0].item() != original_pages[1].item()
            table[0, 7:9].copy_(original_pages.flip(0))
            validate("swap_prefix_pages", q8, required_rejections=0)
            table[0, 7:9].copy_(original_pages)
            missing = table[0, 7].clone()
            table[0, 7] = -1
            validate("missing_prefix_page", q8, required_rejections=0)
            table[0, 7].copy_(missing)
            for page in (192, 255):
                missing = table[0, page].clone()
                table[0, page] = -1
                validate(f"missing_causal_page_{page}", q8, required_rejections=0)
                table[0, page].copy_(missing)
        for arm, (replay, _) in captured.items():
            replay()
            graphs[f"{arm}_{boundary}"] = replay
        torch.npu.synchronize()
        assert all(torch.equal(out, saved_outputs[arm]) for arm, out in outputs.items())
        stage["checks"][boundary] = {"cases": cases, "output_shape": list(q.shape), "same_graph_restored": True}
        publish(result, report, "raw_scale_checked", {"dtype": str(dtype), "boundary": boundary, "cases": cases})

    if dtype == torch.float16:
        native = control.cann_fp16([table], {"tables_ptr": 0}, (q, kp, vp))

        def native_update():
            torch_npu._npu_reshape_and_cache(key=k[begin:], value=v[begin:], key_cache=kp,
                                          value_cache=vp, slot_indices=slots[begin:])
            return native()

        graphs["cann_fp16_ready"] = capture(native)
        graphs["cann_fp16_update"] = capture(native_update)
        profile_calls["cann_fp16_ready"] = native
        profile_calls["cann_fp16_update"] = native_update
    stage["samples_ms"] = timed_arms(graphs, rounds=16)
    stage["median_ms"] = {name: median(samples) for name, samples in stage["samples_ms"].items()}
    publish(result, report, "raw_scale_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name, call in profile_calls.items():
            arm = name.rsplit("_", 1)[0]
            output = result / (name + "-PipeUtilization")
            if arm in BINARIES:
                with selected(arm, entries), patch.object(carried, "token_prefill_carried", linked[arm]):
                    sampled = profile(output, call, "PipeUtilization")
                groups = sampled["groups"]
                assert groups["token_prefill_carried"]["count"] == 12
                assert groups["token_prefill_pairs"]["count"] == 12
                guard_name = "check_causal_mass"
                assert groups[guard_name]["count"] == 12
                if arm == "raw":
                    assert "pack_scales_by_block" not in groups and "pack_query_scales" not in groups
                else:
                    layout = "pack_scales_by_block" if arm == "blocked" else "pack_query_scales"
                    assert groups[layout]["count"] == 3
                assert "pack_query" not in groups
                if name.endswith("_update"):
                    assert groups["quantize_write_tile"]["count"] == 6
            else:
                sampled = profile(output, call, "PipeUtilization")
            stage["profiles"][name] = sampled
    stage["completed"] = True
    publish(result, report, "raw_scale_completed", {"dtype": str(dtype)})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    hashes = {arm: digest(path) for arm, path in BINARIES.items()}
    assert hashes == {"control": CONTROL_SHA, "blocked": CONTROL_SHA, "raw": RAW_SHA}
    entries = {arm: load_entry(arm) for arm in ENTRIES}
    report = {"device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA,
              "prefix_binary_sha256": hashes, "entry_sha256": {arm: digest(path) for arm, path in ENTRIES.items()},
              "raw_guard_sha256": digest(Path("/result/guard_qscale_direct.py")), "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run_dtype(args.output, report, args.fixture, dtype, entries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
