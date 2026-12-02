"""Measure the verified native Q conversion in the complete prefill boundaries."""
import argparse
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import torch_npu

from guard_normalized import check_mass_output
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend_carried as carried, attention_ascend_pairs as pairs, cache, vllm_ascend
from quant_attention.reference import relative_l2
from reference_causal_pair import reference as causal_reference
from run_vendor_full import profile
from score_probe import ObservedPrefix
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_prefix import setup
from verify_full import LinkedPrefix
from verify_quantize import quantize_nearest_even
from verify_native_rounding import FACTORY_SHA, link_kernel, quantize_nearest_even as native_factory
from verify_scale_slots import compare, write_pages


TILES = 128
HEAD_GROUPS = 8
WORKSPACE = {"control": 128, "native": 128, "packed_native": 128}
BINARY = Path("/current/prefix-flex.o")
BINARIES = {"control": BINARY, "native": BINARY, "packed_native": Path("/packed/packed-index.o")}
PREFIX_SHA = "162dac64b2e1b484e1a4d2a3ade6746a58b73ce3530e0b325c595d0b807456f1"
ENTRY = Path("/latest/attention_packed_pages.py")


def load_entry():
    spec = spec_from_file_location("quant_attention._causal_tail_raw", ENTRY)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.npu_paired_paged_prefill


@contextmanager
def selected(entry):
    with (patch.object(pairs, "npu_paired_paged_prefill", entry),
          patch.object(carried, "check_prefix_mass", check_mass_output)):
        yield


class CanonicalSource:
    """Use the trusted 32-tile factory for the static signature and launch metadata."""

    def warmup(self, *args, grid, **options):
        assert args[14] == TILES
        canonical_args = (*args[:15], 32, *args[16:])
        return carried_factory.warmup(*canonical_args, grid=(32, HEAD_GROUPS, 1), **options)


carried_factory = carried.token_prefill_carried


def make_linkers(result):
    linked = {}
    for arm, binary in BINARIES.items():
        directory = result / arm
        directory.mkdir()
        linked[arm] = LinkedPrefix(CanonicalSource(), binary, directory)
    return linked


class QueryQuantizer:
    def __getitem__(self, grid):
        def launch(query, codes, scales, rows, token_stride, head_stride, heads, width, row_tile, start, **options):
            assert (rows, token_stride, head_stride, heads, width, row_tile, start) == (
                8192 * 16, 16 * 128, 128, 16, 128, 32, 0)
            assert grid == (4096, 1, 1) and query.is_contiguous()
            quantize_nearest_even[(rows // 64, 1, 1)](
                query, codes, scales, width, 64, enable_fp_fusion=False, **options)
        return launch


class NativeQueryQuantizer:
    def __init__(self, dtype, result):
        label = "fp16" if dtype == torch.float16 else "bf16"
        self.binary = Path(f"/q-native/{label}_native_clamp.o")
        self.base_sha = FACTORY_SHA[label]
        self.destination = result / "query_native.npubin"
        self.kernel = None
        self.launches = 0

    def __getitem__(self, grid):
        def launch(query, codes, scales, rows, token_stride, head_stride, heads, width, row_tile, start, **options):
            assert (rows, token_stride, head_stride, heads, width, row_tile, start) == (
                8192 * 16, 16 * 128, 128, 16, 128, 32, 0)
            assert grid == (4096, 1, 1) and query.is_contiguous()
            launch_grid = (rows // 64, 1, 1)
            if self.kernel is None:
                compiled = native_factory.warmup(query, codes, scales, width, 64, grid=launch_grid,
                                                 enable_fp_fusion=False, **options)
                assert sha256(compiled.asm["npubin"]).hexdigest() == self.base_sha
                self.kernel = link_kernel(compiled, self.binary, self.destination)
            self.kernel[launch_grid](query, codes, scales, width, 64)
            self.launches += 1
        return launch


def entry_with_width(entry, width, packed, *args, **kw):
    assert kw["workspace_tiles"] == 32
    kw["workspace_tiles"] = width
    kw["grouped_fallback"] = True
    kw["fused_kv"] = True
    kw["normalize_tokens"] = 32
    kw["packed_page_indices"] = packed
    return entry(*args, **kw)


def capture_observed(call, linked, batches):
    flags = []
    observer = ObservedPrefix(carried.check_prefix_mass, lambda mask, *_: flags.append(mask))
    before = linked.launches
    with patch.object(carried, "token_prefill_carried", linked), patch.object(carried, "check_prefix_mass", observer):
        graph = capture(call)
    assert linked.launches - before >= batches and flags
    return graph, flags[-1]


def run_dtype(result, report, fixture, dtype, entrypoint):
    (q, k, v), (table, lengths, offsets, slots), scales, (kp, vp), storage, (q8, kc, vc) = setup(fixture, dtype)
    assert lengths.tolist() == [KEYS] and offsets.tolist() == [0, QUERY]
    begin = KEYS - QUERY
    links = result / str(dtype)
    links.mkdir()
    linked = make_linkers(links)
    native_quantizer = NativeQueryQuantizer(dtype, links)
    options = dict(pv_int8=False, running_max=True, paired_pv=True, value_head_scales=scales)

    def entry(dst, boundary, quantum):
        if boundary == "ready":
            return attention.low_bit_paged_attention(
                q8, kc, vc, table, lengths, offsets, max_query_len=QUERY, max_seq_len=KEYS,
                block_queries=64, block_keys=PAGE, output_dtype=dtype, out=dst, carry_pv=True, **options)
        with (patch.object(cache, "_write_rows", write_pages),
              patch.object(cache, "_quantize_query_tile", quantum)):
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
            quantizer = QueryQuantizer() if arm == "control" else native_quantizer
            before = native_quantizer.launches
            call = partial(entry, out, boundary, quantizer)
            selected_entry = partial(entry_with_width, entrypoint, WORKSPACE[arm], arm == "packed_native")
            with selected(selected_entry):
                captured[arm] = capture_observed(call, linked[arm], stage["launches_per_call"][arm])
            if boundary == "update" and arm != "control":
                assert native_quantizer.launches > before
            else:
                assert native_quantizer.launches == before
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
            exact = {arm: torch.equal(outputs["control"], output) for arm, output in outputs.items()}
            assert all(exact.values()), (boundary, name, exact)
            against_control = {arm: relative_l2(output, outputs["control"]) for arm, output in outputs.items()}
            assert all(error < 0.01 for error in against_control.values()), (boundary, name, against_control)
            cases[name] = {"relative_l2": errors, "rejected": rejected, "exact_vs_control": exact,
                           "relative_l2_vs_control": against_control}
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
        exact_fallback = {arm: all(torch.equal(outputs["control"][pos], outputs[arm][pos])
                                   for pos in positions) for arm in WORKSPACE}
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
        for _ in range(3):
            for arm, (replay, _) in captured.items():
                replay()
                graphs[f"{arm}_{boundary}"] = replay
            torch.npu.synchronize()
            assert all(torch.equal(out, saved_outputs[arm]) for arm, out in outputs.items())
        stage["checks"][boundary] = {"cases": cases, "output_shape": list(q.shape), "same_graph_restored": True}
        publish(result, report, "native_query_full_checked", {"dtype": str(dtype), "boundary": boundary, "cases": cases})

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
    if dtype == torch.float16:
        medians = stage["median_ms"]
        gates = {b: 0.83 * medians[f"cann_fp16_{b}"] for b in ("ready", "update")}
        stage["required_latency_ms"] = gates
        stage["distance_to_gate_ms"] = {
            arm: {b: medians[f"{arm}_{b}"] - gate for b, gate in gates.items()} for arm in WORKSPACE
        }
    publish(result, report, "native_query_full_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name, call in profile_calls.items():
            arm = name.rsplit("_", 1)[0]
            output = result / (name + "-PipeUtilization")
            if arm in WORKSPACE:
                selected_entry = partial(entry_with_width, entrypoint, WORKSPACE[arm], arm == "packed_native")
                with selected(selected_entry), patch.object(carried, "token_prefill_carried", linked[arm]):
                    sampled = profile(output, call, "PipeUtilization")
                groups = sampled["groups"]
                expected_launches = 3 * stage["launches_per_call"][arm]
                for kernel in ("token_prefill_carried", "token_prefill_grouped_output",
                               "check_mass_output", "mark_fallback_groups"):
                    assert groups[kernel]["count"] == expected_launches, (arm, kernel, groups[kernel]["count"])
                assert groups["prepare_page_tiles"]["count"] == 3
                assert "_store_scale_words" not in groups
                assert "finish_contiguous" not in groups
                assert not {"pack_query", "pack_query_scales", "pack_scales_by_block"}.intersection(groups)
                if name.endswith("_update"):
                    assert groups["quantize_write_tile"]["count"] == 6
                    assert groups["quantize_nearest_even"]["count"] == 3
            else:
                sampled = profile(output, call, "PipeUtilization")
            stage["profiles"][name] = sampled
    stage["native_q_sha256"] = digest(native_quantizer.binary)
    stage["native_q_launches"] = native_quantizer.launches
    stage["completed"] = True
    publish(result, report, "native_query_full_completed", {"dtype": str(dtype)})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    assert digest(BINARY) == PREFIX_SHA
    entrypoint = load_entry()
    report = {"device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA,
              "prefix_binary_sha256": PREFIX_SHA, "entry_sha256": digest(ENTRY), "prepare_src_sha256": digest(Path("/kv-prepare-input/prepare_kv.py")), "q_quantizer_sha256": digest(Path("/q-quant-input/verify_quantize.py")),
              "normalized_guard_sha256": digest(Path("/normalized/guard_normalized.py")),
              "binaries_sha256": {arm: digest(binary) for arm, binary in BINARIES.items()},
              "logical_launch": [TILES, HEAD_GROUPS, 1],
              "packed_prepare_sha256": digest(Path("/latest/prepare_kv_with_plan.py")),
              "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run_dtype(args.output, report, args.fixture, dtype, entrypoint)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
