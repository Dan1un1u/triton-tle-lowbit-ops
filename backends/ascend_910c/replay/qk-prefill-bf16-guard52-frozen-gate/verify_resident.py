"""A/B resident K writes and page preparation on frozen 910C prefill."""
import argparse
import re
from contextlib import nullcontext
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
from guard52_reference import bounded_reference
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
import resident_key
from timeline import graph_timeline
import split_write


TILES = 128
WORKSPACE = dict.fromkeys(("control", "resident_pool", "all_valid", "guard52"), TILES)
COMBINE = True
FAST_ARMS = ("all_valid", "guard52") if COMBINE else ("all_valid",)
POOL = 768
SHIFT = 257
WIDE_BUILD = Path("/wide-descriptors")
FAST_BUILD = Path("/all-valid-build")

ROUNDS = 48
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


class ResidentPoolSource(CanonicalSource):
    def warmup(self, *args, grid, **options):
        # Reuse the checked symbol/workspace metadata. The linked binary reads wide descriptors.
        assert args[21] == POOL
        return super().warmup(*args[:21], 256, *args[22:], grid=grid, **options)


def make_linkers(result, dtype, arms):
    mode = TRIALS[dtype]
    binary = mixed_object(dtype)
    linked = {}
    for arm in arms:
        directory = result / arm
        directory.mkdir()
        pool = arm != "control"
        kernel = WIDE_BUILD / f"wide-{mode}.o" if pool else binary
        if arm in FAST_ARMS:
            kernel = FAST_BUILD / f"wide-{mode}.o"
        if arm == "guard52" and dtype == torch.bfloat16:
            kernel = Path("/candidate/wide-bf16.o")
        original = ResidentPoolSource() if pool else CanonicalSource()
        linked[arm] = LinkedPrefix(original, kernel, directory)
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
    workspace = WORKSPACE
    outputs_by_arm = {}
    resident_arms = {"resident_pool": 16, "all_valid": 16, "guard52": 16}
    common_storage = (storage.new_zeros((POOL, *storage.shape[2:])),
                      storage.new_zeros((POOL, *storage.shape[2:])))
    candidate_storage = dict.fromkeys(resident_arms, common_storage)
    candidate_keys = {arm: resident_key.ResidentKey.from_reserved(allocation[0])
                      for arm, allocation in candidate_storage.items()}
    candidate_values = {}
    original_view = cache.view_reserved_kv_page
    wide_table, wide_slots = torch.empty_like(table), torch.empty_like(slots)
    for arm, allocation in candidate_storage.items():
        allocation[1][SHIFT:SHIFT + 256].copy_(storage[1])
        candidate_keys[arm].verify_or_initialize(kc, initialize=True, start=SHIFT)
        candidate_values[arm] = original_view(allocation[1], 8)

    descriptors_seen = []

    def prepare_fast(*args):
        descriptors_seen.append(args[5])
        return resident_key.prepare(*args, emit_all_valid=True)

    for arm in resident_arms:
        entries[arm].kv_buffers = resident_key.buffers
        entries[arm].prepare_kv_with_plan = prepare_fast if arm in FAST_ARMS else resident_key.prepare

    def sync_wide_indices():
        valid = (table >= 0) & (table < 256)
        wide_table.copy_(torch.where(valid, table + SHIFT, torch.where(table < 0, table, POOL)))
        live = (slots >= 0) & (slots < 256 * PAGE)
        wide_slots.copy_(torch.where(live, slots + SHIFT * PAGE, torch.where(slots < 0, slots, POOL * PAGE)))

    def cache_view(allocation, bits):
        for arm, resident in candidate_storage.items():
            if allocation is resident[0]:
                assert bits == 8
                return candidate_keys[arm]
        return original_view(allocation, bits)

    def keep_wide_cache(query, key, value, pages, seq_lens, max_seq_len):
        assert any(key is k for k in candidate_keys.values())
        assert pages.data_ptr() == wide_table.data_ptr() and max_seq_len == KEYS
        return query, key, value, pages

    def check_layout():
        for arm in resident_arms:
            shift = SHIFT
            candidate_keys[arm].verify_or_initialize(kc, start=shift)
            value = candidate_values[arm]
            assert torch.equal(value.codes[shift:shift + 256], vc.codes), arm
            assert torch.equal(value.scales[shift:shift + 256], vc.scales), arm

    sync_wide_indices()
    linked = make_linkers(links, dtype, workspace)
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
        prepared = arm in resident_arms
        pool = arm != "control"
        key, value = (candidate_keys[arm], candidate_values[arm]) if prepared else (kc, vc)
        active_table, active_slots = (wide_table, wide_slots) if pool else (table, slots)
        page_policy = patch.object(cache, "materialize_active_kv", keep_wide_cache) if pool else nullcontext()
        with page_policy:
            if boundary == "ready":
                return attention.low_bit_paged_attention(
                    q8, key, value, active_table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                    block_queries=64, block_keys=PAGE, output_dtype=dtype, out=dst, carry_pv=True, **options)
            quantize = quantize_cann if dtype == torch.float16 else quantize_native
            if prepared:
                append = partial(resident_key.append, tokens=resident_arms[arm])
            else:
                append = append_joint
            with (patch.object(cache, "view_reserved_kv_page", cache_view),
                  patch.object(cache, "quantize_qkv_to_paged", partial(append, quantize))):
                return vllm_ascend.forward_reserved_paged(
                    q, k[begin:], v[begin:], candidate_storage[arm] if prepared else storage,
                    active_table, lengths, offsets, active_slots[begin:], dst,
                    num_actual_tokens=QUERY, max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE,
                    bits=8, carry_pv=True, **options)

    stage = {"checks": {}, "profiles": {}, "launches_per_call": {arm: ceil(TILES / width)
                                                               for arm, width in workspace.items()}}
    report["trials"][str(dtype)] = stage
    graphs = {}
    for boundary in ("ready", "update"):
        outputs = {arm: torch.empty_like(q) for arm in workspace}
        outputs_by_arm[boundary] = outputs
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
                assert changed == (dtype == torch.bfloat16, dtype == torch.float16)
            else:
                assert (native_quantizer.launches, vendor_launches) == before
        cases = {}
        # Only keep the descriptor of the graph captured for this boundary.
        validity_descriptor = descriptors_seen.pop()
        descriptors_seen.clear()

        def validate(name, qref, required_rejections):
            sync_wide_indices()
            print("FLAGOS_EPILOGUE_CHECK_BEGIN", str(dtype), boundary, name, flush=True)
            for replay, _ in captured.values():
                replay()
            torch.npu.synchronize()
            all_valid = not (name.startswith("missing") or name.startswith("out_of_range"))
            flag_value = validity_descriptor[131].item()
            assert flag_value == int(all_valid), (name, flag_value)
            diagnostic = {} if name == "exponent_overflow" else None
            input_reference = qref if boundary == "ready" else from_pytorch()
            ref, flags = causal_reference(input_reference, kc, vc, table, scales, KEYS, dtype, diagnostics=diagnostic)
            uses_bounded = dtype == torch.bfloat16
            bounded, bounded_flags = (bounded_reference(input_reference, kc, vc, table, scales, KEYS, dtype)
                                      if uses_bounded else (ref, flags))
            errors = {}
            for arm, output in outputs.items():
                target = (bounded, bounded_flags) if arm == "guard52" else (ref, flags)
                errors[arm] = compare(output, target[0], captured[arm][1], target[1])
            cross_policy_error = relative_l2(outputs["guard52"], ref)
            assert cross_policy_error < 0.01, (boundary, name, cross_policy_error)
            rejected = int((~flags.bool().all(dim=-1)).sum().item())
            if required_rejections is not None:
                assert rejected == required_rejections, (name, rejected)
            exact = {arm: torch.equal(outputs["control"], output) for arm, output in outputs.items()}
            assert all(equal for arm, equal in exact.items() if arm != "guard52" or not uses_bounded), (boundary, name, exact)
            check_layout()
            against_control = {arm: relative_l2(output, outputs["control"]) for arm, output in outputs.items()}
            assert all(error < 0.01 for error in against_control.values()), (boundary, name, against_control)
            cases[name] = {"relative_l2": errors, "rejected": rejected, "exact_vs_control": exact,
                           "relative_l2_vs_control": against_control, "all_pages_valid": all_valid,
                           "guard52_relative_l2_vs_guard40_reference": cross_policy_error,
                           "guard52_rejected": int((~bounded_flags.bool().all(dim=-1)).sum().item())}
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
                                   for pos in positions) for arm in workspace}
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
            live_k, live_v = k[begin:begin + 32], v[begin:begin + 32]
            original_k, original_v = live_k.clone(), live_v.clone()
            live_k.copy_(original_k.roll(3, dims=-1))
            live_v.copy_(original_v * 0.75)
            validate("changed_key_and_value", q8, required_rejections=0)
            moved = slots[begin:begin + 4]
            original_slots = moved.clone()
            moved[:2].copy_(original_slots[:2].flip(0))
            moved[2] = -1
            moved[3] = 256 * PAGE
            validate("reordered_and_invalid_slots", q8, required_rejections=0)
            moved.copy_(original_slots)
            live_k.copy_(original_k)
            live_v.copy_(original_v)
            saved = q[0, :2].clone()
            q[0, :2].zero_()
            q[0, 1, 0] = 127
            q[0, 1, 1:7] = q.new_tensor([0.5, -0.5, 1.5, -1.5, 2.5, -2.5])
            validate("zero_and_rounding_midpoints", q8, required_rejections=None)
            q[0, :2].copy_(saved)
        sync_wide_indices()
        for _ in range(3):
            for arm, (replay, _) in captured.items():
                replay()
                graphs[f"{arm}_{boundary}"] = replay
            torch.npu.synchronize()
            assert all(torch.equal(out, saved_outputs[arm]) for arm, out in outputs.items())
        check_layout()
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
        kp_pool = kp.new_zeros((POOL, *kp.shape[1:]))
        vp_pool = vp.new_zeros((POOL, *vp.shape[1:]))
        kp_pool[SHIFT:SHIFT + 256].copy_(kp)
        vp_pool[SHIFT:SHIFT + 256].copy_(vp)
        native_pool = control.cann_fp16([wide_table], {"tables_ptr": 0}, (q, kp_pool, vp_pool))

        def update_native_pool():
            torch_npu._npu_reshape_and_cache(key=k[begin:], value=v[begin:], key_cache=kp_pool,
                                            value_cache=vp_pool, slot_indices=wide_slots[begin:])
            return native_pool()

        graphs["cann_poolfp16_ready"] = capture(native_pool)
        graphs["cann_poolfp16_update"] = capture(update_native_pool)
    stage["samples_ms"] = timed_arms(graphs, rounds=ROUNDS)
    stage["median_ms"] = {name: median(samples) for name, samples in stage["samples_ms"].items()}
    if dtype == torch.float16:
        medians = stage["median_ms"]
        gates = {b: 0.83 * medians[f"cann_fp16_{b}"] for b in ("ready", "update")}
        stage["required_latency_ms"] = gates
        stage["pool_required_latency_ms"] = {b: 0.83 * medians[f"cann_poolfp16_{b}"] for b in ("ready", "update")}
        stage["pool_distance_to_gate_ms"] = {
            arm: {b: medians[f"{arm}_{b}"] - limit for b, limit in stage["pool_required_latency_ms"].items()}
            for arm in resident_arms
        }
        stage["distance_to_gate_ms"] = {
            arm: {b: medians[f"{arm}_{b}"] - gate for b, gate in gates.items()} for arm in WORKSPACE
        }
    publish(result, report, "kv_head_dispatch_full_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name, replay in graphs.items():
            if not name.endswith('_update'):
                continue
            arm = name.rsplit("_", 1)[0]
            output = result / (name + "-PipeUtilization")
            sampled = profile(output, replay, "PipeUtilization")
            sampled["device_timeline"] = graph_timeline(result, sampled, digest)
            if arm in workspace:
                groups = {re.sub(r"_[0-9]+$", "", label): item
                          for label, item in sampled["groups"].items()}
                expected_launches = 3 * stage["launches_per_call"][arm]
                tail = ("prepare_epilogue_fallback_tiles",)
                for kernel in ("token_prefill_carried", "token_prefill_grouped_output", *tail):
                    assert groups[kernel]["count"] == expected_launches, (arm, kernel, groups[kernel]["count"])
                assert "mark_fallback_groups" not in groups
                assert groups["pack_rejected_bits"]["count"] == expected_launches
                assert "check_mass_output" not in groups
                page_kernel = "prepare_resident_value" if arm in resident_arms else "prepare_page_tiles"
                assert groups[page_kernel]["count"] == 3
                if arm in resident_arms:
                    assert "prepare_page_tiles" not in groups
                assert not {"_materialize_kv_pages", "_store_scale_words"}.intersection(groups)
                assert "finish_contiguous" not in groups
                assert not {"pack_query", "pack_query_scales", "pack_scales_by_block"}.intersection(groups)
                if name.endswith("_update"):
                    writer = "write_resident_kv" if arm in resident_arms else "write_kv_pages_joint"
                    assert groups[writer]["count"] == 3
                    assert "quantize_write_tile" not in groups
                    assert groups["aclnnDynamicQuantV2_DynamicQuant_DynamicQuant"]["count"] == 3
                    assert groups["fix_zero_scales"]["count"] == 3
            stage["profiles"][name] = sampled
            publish(result, report, "resident_device_timeline", {"dtype": str(dtype), "arm": name})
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
    sparse = Path("/result/attention_sparse_fallback.py")
    entries = {arm: load_entry(sparse, arm) for arm in WORKSPACE}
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
        "comparison": "F16 CANN Q with zero guard; BF16 native Q; same paged main and PV",
        "resident_key_source_sha256": digest(Path(resident_key.__file__)),
        "cache_checks": "shared cache contents and independent outputs checked",
        "profile_mode": "ACLGraph replay",
        "resident_arm_cache_addresses": "identical",
        "vendor_q_proof_sha256": VENDOR_Q_SHA,
        "epilogue_binary_sha256": binaries,
        "ordered_binary_sha256": {mode: digest(mixed_object(dtype)) for dtype, mode in TRIALS.items()},
        "pack_report_sha256": PACK_HASH,
        "pack_source_sha256": pack_proof["source_sha256"],
        "joint_writer_report_sha256": WRITER_HASH,
        "joint_writer_sha256": writer_proof["source_sha256"],
        "tile_report_sha256": digest(MEASURED),
        "pool": {"pages": POOL, "shift": SHIFT, "descriptor_bits": 14},
        "combines_valid_page_hoist_with_split_writer": COMBINE,
        "split_writer_sha256": digest(Path(split_write.__file__)),
        "split_writer_certificate_sha256": digest(Path("/writer-test/entry/report.json")),
        "all_valid_binary_sha256": {mode: digest(FAST_BUILD / f"wide-{mode}.o")
                                     for mode in TRIALS.values()},
        "guard52_bf16_sha256": digest(Path("/candidate/wide-bf16.o")),
        "guard52_fp16": "unchanged guard40 binary and schedule",
        "wide_binary_sha256": {mode: digest(WIDE_BUILD / f"wide-{mode}.o") for mode in TRIALS.values()},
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
