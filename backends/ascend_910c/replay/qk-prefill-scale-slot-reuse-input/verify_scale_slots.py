"""Compare one K scale reuse wait per page and per page pair."""
import argparse
from hashlib import sha256
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import torch_npu

from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend_carried as carried, attention_ascend_pairs as pairs, cache, vllm_ascend
from quant_attention.reference import relative_l2
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_prefix import setup
from verify_half_prob_full import capture_observed
from pack_prefix_scale import PackedKPrefix
from reference_folded_k import reference
from run_vendor_full import profile
from kv_tile import write_rows

SOURCE_SHA = "8bbf0c3bef7ac4807e57c23a6eaccd48cf8985a93ce3658f3eeea7d4e9e69883"
BINARY_SHA = "d6b173228edd53e97cc4c16d58f6363181face9eeced2a581b205de3ec85a5eb"
CANDIDATE = Path("/joined/attention_joined_tail.py")
BINARIES = {"per_page": Path("/p-layout/contiguous.o"), "per_pair": Path("/result/pair-scales.o")}
BASE_WRITE = cache._write_rows


def write_pages(source, output, slots, capacity, head_scales=None):
    if slots is not None and source.shape == (QUERY, 2, 128):
        assert output.bits == 8 and output.codes.shape[1] == PAGE
        assert capacity == output.codes.shape[0] * PAGE
        return write_rows(source, output, slots, head_scales, tile=32)
    return BASE_WRITE(source, output, slots, capacity, head_scales)


def load_candidate():
    assert digest(Path(pairs.__file__)) == SOURCE_SHA
    spec = spec_from_file_location("quant_attention._joined_tail", CANDIDATE)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.npu_paired_paged_prefill


def compare(output, expected, got_flags, expected_flags):
    assert torch.equal(got_flags, expected_flags)
    err = relative_l2(output, expected)
    assert output.isfinite().all().item() and err < 0.01, err
    return err


def run_dtype(output, report, fixture, dtype, plans):
    (q, k, v), (table, lengths, offsets, slots), scales, (kp, vp), storage, (q8, kc, vc) = setup(fixture, dtype)
    begin = KEYS - QUERY
    links = {}
    for label in plans:
        directory = output / (str(dtype) + "-" + label)
        directory.mkdir()
        links[label] = PackedKPrefix(carried.token_prefill_carried, BINARIES[label], directory)

    stage = {"checks": {}, "profiles": {}}
    report["trials"][str(dtype)] = stage
    graphs = {}
    profile_calls = {}
    p = dict(pv_int8=False, running_max=True, paired_pv=True, value_head_scales=scales)

    def entry(dst, boundary, arm):
        if boundary == "ready":
            return attention.low_bit_paged_attention(
                q8, kc, vc, table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                block_queries=64, block_keys=PAGE, output_dtype=dtype, out=dst, carry_pv=True, **p)
        with patch.object(cache, "_write_rows", write_pages):
            return vllm_ascend.forward_reserved_paged(
                q, k[begin:], v[begin:], storage, table, lengths, offsets, slots[begin:], dst,
                num_actual_tokens=QUERY, max_query_len=QUERY, max_seq_len=KEYS, scale=SCALE,
                bits=8, carry_pv=True, **p)

    for boundary in ("ready", "update"):
        outputs = {a: torch.empty_like(q) for a in plans}
        calls = {a: partial(entry, y, boundary, a) for a, y in outputs.items()}
        profile_calls.update({a + "_" + boundary: call for a, call in calls.items()})
        observed = {}
        for a, call in calls.items():
            with patch.object(pairs, "npu_paired_paged_prefill", plans[a]):
                observed[a] = capture_observed(call, links[a])
        cases = {}
        def validate(case, qref, required_rejections=None):
            for graph, _ in observed.values():
                graph()
            torch.npu.synchronize()
            expected, flags = reference(qref, kc, vc, table, scales, KEYS, dtype,
                                        folded_k=True, weight_mode="half_mul")
            if required_rejections is not None:
                assert int((~flags.bool().all(-1)).sum().item()) == required_rejections
            checks = {a: compare(result, expected, observed[a][1], flags) for a, result in outputs.items()}
            exact = torch.equal(outputs["per_pair"], outputs["per_page"])
            assert exact, (dtype, boundary, case)
            cases[case] = {"relative_l2": checks, "output_delta_l2": 0.0, "exact": exact,
                           "rejected": int((~flags.bool().all(-1)).sum().item())}

        validate("nominal", q8, required_rejections=0)
        original = {a: y.clone() for a, y in outputs.items()}
        positions = ((slice(0, 64), slice(0, 2)), (slice(64, 128), slice(8, 10)))
        payload = q8.scales if boundary == "ready" else q
        saved = [payload[i].clone() for i in positions]
        for i, v0 in zip(positions, saved):
            payload[i].copy_(v0 * 128)
        hot = q8 if boundary == "ready" else cache.quantize_token_heads(q, 8)
        validate("force_two_rejections", hot, required_rejections=2)
        cases["force_two_rejections"]["rejected_output_exact"] = all(
            torch.equal(outputs["per_pair"][i], outputs["per_page"][i]) for i in positions)
        for i, v0 in zip(positions, saved):
            payload[i].copy_(v0)

        if boundary == "ready":
            old_page = table[0, 7].clone()
            table[0, 7] = -1
            validate("missing_prefix_page", q8, required_rejections=0)
            table[0, 7].copy_(old_page)

        for a, (graph, _) in observed.items():
            graph()
            graphs[a + "_" + boundary] = graph
        torch.npu.synchronize()
        assert all(torch.equal(original[a], y) for a, y in outputs.items())
        stage["checks"][boundary] = {"shape": list(q.shape), "cases": cases, "same_graph_restored": True}
        publish(output, report, "joined_tail_correctness", {"dtype": str(dtype), "boundary": boundary, "cases": cases})

    if dtype == torch.float16:
        native = control.cann_fp16([table], {"tables_ptr": 0}, (q, kp, vp))
        graphs["cann_fp16_ready"] = capture(native)
        profile_calls["cann_fp16_ready"] = native

        def native_update():
            torch_npu._npu_reshape_and_cache(key=k[begin:], value=v[begin:], key_cache=kp,
                                          value_cache=vp, slot_indices=slots[begin:])
            return native()

        graphs["cann_fp16_update"] = capture(native_update)
        profile_calls["cann_fp16_update"] = native_update
    stage["samples_ms"] = timed_arms(graphs, rounds=16)
    stage["median_ms"] = {a: median(v) for a, v in stage["samples_ms"].items()}
    publish(output, report, "joined_tail_latency", {"dtype": str(dtype), **stage["median_ms"]})
    if dtype == torch.float16:
        with patch.object(pairs, "npu_paired_paged_prefill", plans["per_pair"]):
            for arm, call in profile_calls.items():
                label = arm.rsplit("_", 1)[0]
                if label in links:
                    with patch.object(carried, "token_prefill_carried", links[label]):
                        result = profile(output / (arm + "-PipeUtilization"), call, "PipeUtilization")
                else:
                    result = profile(output / (arm + "-PipeUtilization"), call, "PipeUtilization")
                counts = {name: row["count"] for name, row in result["groups"].items()}
                if label in links:
                    assert counts["token_prefill_carried"] == 12, counts
                    assert counts["check_prefix_mass"] == 12, counts
                    assert counts["token_prefill_pairs"] == 12, counts
                    if arm.endswith("_update"):
                        assert counts["quantize_write_tile"] == 6 and "_quantize_token_heads" not in counts, counts
                stage["profiles"][arm] = result
                publish(output, report, "scale_slot_boundary_profile", {"arm": arm, "counts": counts})
    stage["completed"] = True
    publish(output, report, "joined_tail_completed", {"dtype": str(dtype)})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    joined = load_candidate()
    plans = {label: joined for label in BINARIES}
    hashes = {name: digest(path) for name, path in BINARIES.items()}
    assert hashes["per_page"] == BINARY_SHA and hashes["per_pair"] != BINARY_SHA
    marker = b"  func.func @token_prefill_carried_mix_aiv("
    baseline = Path("/p-layout/contiguous.mlir").read_bytes()
    candidate = Path("/result/pair-scales.mlir").read_bytes()
    assert baseline.count(marker) == candidate.count(marker) == 1
    aiv = baseline.split(marker)[1]
    assert aiv == candidate.split(marker)[1]
    report = {"device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA,
              "candidate_sha256": digest(CANDIDATE), "unchanged_aiv_sha256": sha256(aiv).hexdigest(), "prefix_binary_sha256": hashes,
              "kv_kernel_sha256": digest(Path("/kv/kv_tile.py")), "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run_dtype(args.output, report, args.fixture, dtype, plans)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
