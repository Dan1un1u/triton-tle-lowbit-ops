"""Measure vendor Q staging with the original PyTorch quantization reference."""
import argparse
import json
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import torch_npu

from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend_carried as carried, cache, vllm_ascend
from quant_attention.reference import relative_l2
from reference_causal_pair import reference as causal_reference
from run_vendor_full import profile
from verify_cann_query import fix_zero_scales
from verify_epilogue_support import observe_fused_flags
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_native_query_full import (
    CanonicalSource, LinkedPrefix, NativeQueryQuantizer,
    entry_with_width, selected,
)
from verify_input_reduction import reference as quantize_reference
from verify_prefix import setup
from verify_scale_slots import compare
from write_joint import write_joint


TILES = 128
WORKSPACE = dict.fromkeys(("control", "cann_query"), TILES)
ROUNDS = 32
ORDERED = Path("/ordered")
BALANCED = Path("/balanced-orders")
TRIALS = {torch.float16: "fp16", torch.bfloat16: "bf16"}
BUILD = Path("/ep-build")
MEASURED = Path("/ep-tested/epilogue-tile-report.json")
WRITER_REPORT = Path("/writer-data/entry/report.json")
WRITER_HASH = "e7ad29ea79dc1e1f286841802dd1651a70d2aa10e31ebd5b77213c1a0ba09ebd"
WRITER_ARM = "fused32_nearest"
PACK_REPORT = Path("/pack-data/entry/report.json")
PACK_HASH = "78d2c707feee46d2bc52f5cedbed63846337d0394212dda8314f3effa409cdf7"
VENDOR_Q_PROOF = Path("/vendor-q-proof/entry/report.json")
VENDOR_Q_SHA = "b7a40c91df84cf37df22f4dda30fad6317a72251c74e1f03f8435a50401a3551"


def load_entry(path, arm):
    spec = spec_from_file_location(f"quant_attention._epilogue_full_{arm}", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_linkers(result, dtype):
    mode = TRIALS[dtype]
    binary = mixed_object(dtype)
    linked = {}
    for arm in WORKSPACE:
        directory = result / arm
        directory.mkdir()
        linked[arm] = LinkedPrefix(CanonicalSource(), binary, directory)
    return linked


def mixed_object(dtype):
    if dtype == torch.float16:
        return BALANCED / "balanced-fp16.o"
    return ORDERED / "kv_head_reverse-bf16.o"


def capture_observed(call, linked, arm, entry_module, batches):
    return observe_fused_flags(call, linked, entry_module, batches)


def append_joint(quantizer, query, key, value, slot_mapping, k_cache, v_cache, *, value_head_scales=None):
    _, _, heads = cache._validate_cache_write(key, value, slot_mapping, k_cache, v_cache)
    cache._validate_value_head_scales(value_head_scales, heads, value.device)
    cache._validate_source(query)
    assert query.shape == (QUERY, 16, 128) and value_head_scales is not None
    assert k_cache.bits == v_cache.bits == 8
    quantized = quantizer(query)
    write_joint(key, value, slot_mapping, k_cache, v_cache, value_head_scales, rows=32, magic_round=True)
    return quantized


def run_dtype(result, report, fixture, dtype, entries):
    (q, k, v), (table, lengths, offsets, slots), scales, (kp, vp), storage, (q8, kc, vc) = setup(fixture, dtype)
    assert lengths.tolist() == [KEYS] and offsets.tolist() == [0, QUERY]
    begin = KEYS - QUERY
    links = result / str(dtype)
    links.mkdir()
    linked = make_linkers(links, dtype)
    native_quantizer = NativeQueryQuantizer(dtype, links)
    vendor_launches = 0
    options = dict(pv_int8=False, running_max=True, paired_pv=True, value_head_scales=scales)

    def quantize_native(query):
        quantized = cache._empty_token_rows(query, 8)
        rows = query.shape[0] * query.shape[1]
        native_quantizer[(rows // 32, 1, 1)](
            query, quantized.codes, quantized.scales, rows, *query.stride()[:2], 16, 128, 32, 0,
            num_warps=4, multibuffer=False,
        )
        return quantized

    def quantize_cann(query):
        nonlocal vendor_launches
        assert query.is_contiguous()
        rows = QUERY * 16
        codes, scales = torch_npu.npu_dynamic_quant(query.view(rows, 128))
        fix_zero_scales[(rows // 1024, 1, 1)](scales, 1024, num_warps=4, multibuffer=False)
        vendor_launches += 1
        return cache.QuantizedRows(codes.view(QUERY, 16, 128), scales.view(QUERY, 16), 128, 8)

    def from_pytorch():
        codes, scales = quantize_reference(q)
        return cache.QuantizedRows(codes.to(q.device), scales.to(q.device), 128, 8)

    def entry(dst, boundary, arm):
        if boundary == "ready":
            return attention.low_bit_paged_attention(
                q8, kc, vc, table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                block_queries=64, block_keys=PAGE, output_dtype=dtype, out=dst, carry_pv=True, **options)
        quantize = quantize_native if arm == "control" else quantize_cann
        with patch.object(cache, "quantize_qkv_to_paged", partial(append_joint, quantize)):
            return run_update(dst)

    def run_update(dst):
        return vllm_ascend.forward_reserved_paged(
            q, k[begin:], v[begin:], storage, table, lengths, offsets, slots[begin:], dst,
            num_actual_tokens=QUERY, max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE,
            bits=8, carry_pv=True, **options)

    stage = {"checks": {}, "profiles": {}, "launches_per_call": {arm: ceil(TILES / width)
                                                               for arm, width in WORKSPACE.items()}}
    report["trials"][str(dtype)] = stage
    graphs, profile_calls = {}, {}
    for boundary in ("ready", "update"):
        outputs = {arm: torch.empty_like(q) for arm in WORKSPACE}
        captured = {}
        for arm, out in outputs.items():
            before = (native_quantizer.launches, vendor_launches)
            call = partial(entry, out, boundary, arm)
            selected_entry = partial(entry_with_width, entries[arm].npu_paired_paged_prefill, TILES, True)
            with selected(selected_entry):
                captured[arm] = capture_observed(call, linked[arm], arm, entries[arm], stage["launches_per_call"][arm])
            if boundary == "update":
                after = (native_quantizer.launches, vendor_launches)
                changed = tuple(a > b for a, b in zip(after, before))
                assert changed == (arm == "control", arm == "cann_query")
            else:
                assert (native_quantizer.launches, vendor_launches) == before
            profile_calls[f"{arm}_{boundary}"] = call
        cases = {}

        def validate(name, qref, required_rejections):
            print("FLAGOS_EPILOGUE_CHECK_BEGIN", str(dtype), boundary, name, flush=True)
            for replay, _ in captured.values():
                replay()
            torch.npu.synchronize()
            diagnostic = {} if name == "exponent_overflow" else None
            input_reference = qref if boundary == "ready" else from_pytorch()
            ref, flags = causal_reference(input_reference, kc, vc, table, scales, KEYS, dtype, diagnostics=diagnostic)
            errors = {arm: compare(output, ref, captured[arm][1], flags) for arm, output in outputs.items()}
            rejected = int((~flags.bool().all(dim=-1)).sum().item())
            if required_rejections is not None:
                assert rejected == required_rejections, (name, rejected)
            exact = {arm: torch.equal(outputs["control"], output) for arm, output in outputs.items()}
            if boundary == "ready":
                assert all(exact.values()), (boundary, name, exact)
            against_control = {arm: relative_l2(output, outputs["control"]) for arm, output in outputs.items()}
            assert all(error < 0.01 for error in against_control.values()), (boundary, name, against_control)
            cases[name] = {"relative_l2": errors, "rejected": rejected, "exact_vs_control": exact,
                           "relative_l2_vs_control": against_control}
            if diagnostic is not None:
                assert diagnostic["nonfinite_mass_rows"] > 0
                cases[name].update(diagnostic)
            print("FLAGOS_EPILOGUE_CHECK_END", str(dtype), boundary, name, errors, flush=True)

        validate("nominal", q8, required_rejections=0)
        saved_outputs = {arm: out.clone() for arm, out in outputs.items()}
        positions = ((slice(0, 64), slice(0, 2)), (slice(64, 128), slice(8, 10)))
        payload = q8.scales if boundary == "ready" else q
        saved_inputs = [payload[pos].clone() for pos in positions]
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original * 128)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("force_two_rejections", hot, required_rejections=2)
        exact_fallback = {arm: all(torch.equal(outputs["control"][pos], outputs[arm][pos])
                                   for pos in positions) for arm in WORKSPACE}
        if boundary == "ready":
            assert all(exact_fallback.values())
        cases["force_two_rejections"]["rejected_output_exact"] = exact_fallback
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original * 1024)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("exponent_overflow", hot, required_rejections=2)
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original)
        # Both logical tasks lie in the first worker's contiguous span.
        same_worker = ((slice(0, 64), slice(0, 2)), (slice(64, 128), slice(0, 2)))
        same_inputs = [payload[pos].clone() for pos in same_worker]
        for pos, original in zip(same_worker, same_inputs):
            payload[pos].copy_(original * 1024)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("two_rejections_in_one_worker", hot, required_rejections=2)
        for pos, original in zip(same_worker, same_inputs):
            payload[pos].copy_(original)
        many = (slice(0, 25 * 64), slice(0, 2))
        many_saved = payload[many].clone()
        payload[many].copy_(many_saved * 1024)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("twenty_five_rejections_in_one_worker", hot, required_rejections=25)
        payload[many].copy_(many_saved)

        if boundary == "ready":
            original_pages = table[0, 7:9].clone()
            assert original_pages[0].item() != original_pages[1].item()
            table[0, 7:9].copy_(original_pages.flip(0))
            validate("swap_prefix_pages", q8, required_rejections=0)
            table[0, 7:9].copy_(original_pages)
            missing = table[0, 7].clone()
            table[0, 7] = -1
            validate("missing_prefix_page", q8, required_rejections=0)
            table[0, 7] = 256
            validate("out_of_range_prefix_page", q8, required_rejections=0)
            table[0, 7].copy_(missing)
            for page in (192, 255):
                missing = table[0, page].clone()
                table[0, page] = -1
                validate(f"missing_causal_page_{page}", q8, required_rejections=0)
                table[0, page].copy_(missing)
        else:
            saved = q[0, :2].clone()
            q[0, :2].zero_()
            q[0, 1, 0] = 127
            q[0, 1, 1:7] = q.new_tensor([0.5, -0.5, 1.5, -1.5, 2.5, -2.5])
            validate("zero_and_rounding_midpoints", q8, required_rejections=None)
            q[0, :2].copy_(saved)
        for _ in range(3):
            for arm, (replay, _) in captured.items():
                replay()
                graphs[f"{arm}_{boundary}"] = replay
            torch.npu.synchronize()
            assert all(torch.equal(out, saved_outputs[arm]) for arm, out in outputs.items())
        stage["checks"][boundary] = {"cases": cases, "output_shape": list(q.shape), "same_graph_restored": True}
        publish(result, report, "kv_head_dispatch_full_checked", {"dtype": str(dtype), "boundary": boundary, "cases": cases})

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
    stage["samples_ms"] = timed_arms(graphs, rounds=ROUNDS)
    stage["median_ms"] = {name: median(samples) for name, samples in stage["samples_ms"].items()}
    if dtype == torch.float16:
        medians = stage["median_ms"]
        gates = {b: 0.83 * medians[f"cann_fp16_{b}"] for b in ("ready", "update")}
        stage["required_latency_ms"] = gates
        stage["distance_to_gate_ms"] = {
            arm: {b: medians[f"{arm}_{b}"] - gate for b, gate in gates.items()} for arm in WORKSPACE
        }
    publish(result, report, "kv_head_dispatch_full_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name, call in profile_calls.items():
            arm = name.rsplit("_", 1)[0]
            output = result / (name + "-PipeUtilization")
            if arm in WORKSPACE:
                selected_entry = partial(entry_with_width, entries[arm].npu_paired_paged_prefill, TILES, True)
                with selected(selected_entry), patch.object(carried, "token_prefill_carried", linked[arm]):
                    sampled = profile(output, call, "PipeUtilization")
                groups = sampled["groups"]
                expected_launches = 3 * stage["launches_per_call"][arm]
                tail = ("prepare_epilogue_fallback_tiles",)
                for kernel in ("token_prefill_carried", "token_prefill_grouped_output", *tail):
                    assert groups[kernel]["count"] == expected_launches, (arm, kernel, groups[kernel]["count"])
                assert "mark_fallback_groups" not in groups
                assert groups["pack_rejected_bits"]["count"] == expected_launches
                assert "check_mass_output" not in groups
                assert groups["prepare_page_tiles"]["count"] == 3
                assert "_store_scale_words" not in groups
                assert "finish_contiguous" not in groups
                assert not {"pack_query", "pack_query_scales", "pack_scales_by_block"}.intersection(groups)
                if name.endswith("_update"):
                    assert groups["write_kv_pages_joint"]["count"] == 3
                    assert "quantize_write_tile" not in groups
                    if arm == "control":
                        assert groups["quantize_nearest_even"]["count"] == 3
                    else:
                        assert groups["aclnnDynamicQuantV2_DynamicQuant_DynamicQuant"]["count"] == 3
                        assert groups["fix_zero_scales"]["count"] == 3
            else:
                sampled = profile(output, call, "PipeUtilization")
            stage["profiles"][name] = sampled
    stage["native_q_sha256"] = digest(native_quantizer.binary)
    stage["native_q_launches"] = native_quantizer.launches
    stage["vendor_q_launches"] = vendor_launches
    stage["completed"] = True
    publish(result, report, "kv_head_dispatch_full_completed", {"dtype": str(dtype)})



@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    assert digest(args.fixture) == FIXTURE_SHA
    assert digest(VENDOR_Q_PROOF) == VENDOR_Q_SHA
    vendor_q_proof = json.loads(VENDOR_Q_PROOF.read_bytes())
    for arm in vendor_q_proof["trials"].values():
        assert arm["completed"] and all(case["cann_zero_fixed"]["eligible"] for case in arm["checks"].values())
    assert digest(WRITER_REPORT) == WRITER_HASH
    writer_proof = json.loads(WRITER_REPORT.read_bytes())
    assert writer_proof["source_sha256"] == digest(Path("/writer/write_joint.py"))
    for dtype in TRIALS:
        writer_trial = writer_proof["trials"][str(dtype)]
        assert writer_trial["completed"]
        assert WRITER_ARM in writer_trial["median_ms"] and len(writer_trial["checks"]) == 5
        assert all(case[WRITER_ARM]["exact"] for case in writer_trial["checks"].values())
    measured = json.loads(MEASURED.read_bytes())
    binaries = {mode: digest(BUILD / f"epilogue-{mode}.o") for mode in TRIALS.values()}
    assert binaries == measured["binaries_sha256"]
    entries = dict.fromkeys(WORKSPACE, load_entry(Path("/result/attention_sparse_fallback.py"), "sparse"))
    assert digest(PACK_REPORT) == PACK_HASH
    pack_proof = json.loads(PACK_REPORT.read_bytes())
    assert pack_proof["source_sha256"] == digest(Path("/pack/pack_rejected.py"))
    for dtype in TRIALS:
        pack_trial = pack_proof["trials"][str(dtype)]
        assert pack_trial["completed"] and len(pack_trial["checks"]) == 6
        assert all(check["exact"] for check in pack_trial["checks"].values())
    report = {
        "device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA,
        "rounds": ROUNDS,
        "vendor_q_proof_sha256": VENDOR_Q_SHA,
        "epilogue_binary_sha256": binaries,
        "ordered_binary_sha256": {mode: digest(mixed_object(dtype)) for dtype, mode in TRIALS.items()},
        "pack_report_sha256": PACK_HASH,
        "pack_source_sha256": pack_proof["source_sha256"],
        "joint_writer_report_sha256": WRITER_HASH,
        "joint_writer_sha256": writer_proof["source_sha256"],
        "tile_report_sha256": digest(MEASURED),
        "entries_sha256": {arm: digest(Path(module.__file__)) for arm, module in entries.items()},
        "prepare_epilogue_sha256": digest(Path("/result/prepare_epilogue_pages.py")),
        "trials": {},
    }
    for dtype in TRIALS:
        run_dtype(args.output, report, args.fixture, dtype, entries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
