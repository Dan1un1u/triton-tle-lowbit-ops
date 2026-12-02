"""Compare capped and guarded uncapped BF16 probabilities on the fixed prefill."""
import argparse
from contextlib import contextmanager
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import torch_npu

from check_causal_mass import check_causal_mass
from pack_prefix_scale import PackedKPrefix
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend_carried as carried, attention_ascend_pairs as pairs, cache, vllm_ascend
from quant_attention.reference import relative_l2
from reference_causal_pair import reference as causal_reference
from run_vendor_full import profile
from verify_half_prob_full import capture_observed
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_prefix import setup
from verify_scale_slots import compare, write_pages


BINARIES = {"cap": Path("/causal/causal-pair.o"), "no_cap": Path("/result/no-cap.o")}
BASELINE_SHA = "1ec4c3f39dd93be789b087db84c1ad920ac125f9571f8a2dd674de10ace4771a"
FUSED_ENTRY = Path("/causal/attention_causal_tail.py")


def load_fused_entry():
    spec = spec_from_file_location("quant_attention._causal_tail", FUSED_ENTRY)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.npu_paired_paged_prefill


@contextmanager
def selected(arm, plans):
    call, guard = plans[arm]
    with (patch.object(pairs, "npu_paired_paged_prefill", call),
          patch.object(carried, "check_prefix_mass", guard)):
        yield


def run_dtype(result, report, fixture, dtype, plans):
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

    stage = {"checks": {}, "profiles": {}}
    report["trials"][str(dtype)] = stage
    graphs, profile_calls = {}, {}
    for boundary in ("ready", "update"):
        outputs = {arm: torch.empty_like(q) for arm in BINARIES}
        captured = {}
        for arm, out in outputs.items():
            call = partial(entry, out, boundary)
            with selected(arm, plans):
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
            assert torch.equal(outputs["cap"], outputs["no_cap"]), (dtype, boundary, name)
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
        exact_fallback = all(torch.equal(outputs["cap"][pos], outputs["no_cap"][pos]) for pos in positions)
        assert exact_fallback
        cases["force_two_rejections"]["rejected_output_exact"] = exact_fallback
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original * 1024)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("exponent_overflow", hot, required_rejections=2)
        for pos, original in zip(positions, saved_inputs):
            payload[pos].copy_(original)

        if boundary == "ready":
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
        publish(result, report, "cap_checked", {"dtype": str(dtype), "boundary": boundary, "cases": cases})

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
    publish(result, report, "cap_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name, call in profile_calls.items():
            arm = name.rsplit("_", 1)[0]
            output = result / (name + "-PipeUtilization")
            if arm in BINARIES:
                with selected(arm, plans), patch.object(carried, "token_prefill_carried", linked[arm]):
                    sampled = profile(output, call, "PipeUtilization")
                groups = sampled["groups"]
                assert groups["token_prefill_carried"]["count"] == 12
                assert groups["token_prefill_pairs"]["count"] == 12
                guard_name = "check_causal_mass"
                assert groups[guard_name]["count"] == 12
                if name.endswith("_update"):
                    assert groups["quantize_write_tile"]["count"] == 6
            else:
                sampled = profile(output, call, "PipeUtilization")
            stage["profiles"][name] = sampled
    stage["completed"] = True
    publish(result, report, "cap_completed", {"dtype": str(dtype)})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    hashes = {arm: digest(path) for arm, path in BINARIES.items()}
    assert hashes["cap"] == BASELINE_SHA and hashes["no_cap"] != BASELINE_SHA
    entry = load_fused_entry()
    plans = {arm: (entry, check_causal_mass) for arm in BINARIES}
    report = {"device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA,
              "prefix_binary_sha256": hashes, "fused_entry_sha256": digest(FUSED_ENTRY), "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run_dtype(args.output, report, args.fixture, dtype, plans)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
