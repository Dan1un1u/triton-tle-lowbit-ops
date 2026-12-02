"""Compare single-launch scheduling and UnitFlag QK reuse, alone and together."""
import argparse
from contextlib import contextmanager
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import torch_npu

from guard_qscale_direct import check_causal_mass as check_raw_mass
from pack_prefix_scale import PackedKPrefix
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import attention, attention_ascend_carried as carried, attention_ascend_pairs as pairs, cache, vllm_ascend
from reference_causal_pair import reference as causal_reference
from run_vendor_full import profile
from score_probe import ObservedPrefix
from verify_headwise import FIXTURE_SHA, KEYS, PAGE, QUERY, SCALE, capture, control
from verify_prefix import setup
from verify_scale_slots import compare, write_pages


TILES = 128
HEAD_GROUPS = 8
WORKSPACE = {"control": 32, "wide": 128, "reuse": 32, "combined": 128}
BINARIES = {
    "control": Path("/scale-direct/qscale-direct.o"),
    "wide": Path("/flex/prefix-flex.o"),
    "reuse": Path("/reuse/unitflag-reuse.o"),
    "combined": Path("/result/prefix-flex.o"),
}
BINARY_HASHES = {
    "control": "38ebcfd1a2be96e1b14662e8699f5858cdc2da9b368e866ef45fb55e49ee869c",
    "wide": "0555879f0e0c7eebc033d0c1139d08d0743d5f156d69f85a5fc1fd728fbde0bc",
    "reuse": "49b22b555945db1d95fa57f02a18ab9b88cfc2a76040b444338822bfaa8d374e",
}
ENTRY = Path("/result/attention_qscale_direct.py")


def load_entry():
    spec = spec_from_file_location("quant_attention._causal_tail_raw", ENTRY)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.npu_paired_paged_prefill


@contextmanager
def selected(entry):
    with (patch.object(pairs, "npu_paired_paged_prefill", entry),
          patch.object(carried, "check_prefix_mass", check_raw_mass)):
        yield


class CanonicalSource:
    """Use the trusted 32-tile factory for the static signature and launch metadata."""

    def warmup(self, *args, grid, **options):
        assert args[14] == TILES
        canonical_args = (*args[:15], 32, *args[16:])
        return carried_factory.warmup(*canonical_args, grid=(32, HEAD_GROUPS, 1), **options)


carried_factory = carried.token_prefill_carried


def entry_with_width(entry, width, *args, **kw):
    assert kw["workspace_tiles"] == 32
    kw["workspace_tiles"] = width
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
    linked = {}
    for arm, binary in BINARIES.items():
        link_dir = result / (str(dtype) + "-" + arm)
        link_dir.mkdir()
        linked[arm] = PackedKPrefix(CanonicalSource(), binary, link_dir)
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

    stage = {"checks": {}, "profiles": {}, "launches_per_call": {arm: ceil(TILES / width)
                                                               for arm, width in WORKSPACE.items()}}
    report["trials"][str(dtype)] = stage
    graphs, profile_calls = {}, {}
    for boundary in ("ready", "update"):
        outputs = {arm: torch.empty_like(q) for arm in WORKSPACE}
        captured = {}
        for arm, out in outputs.items():
            call = partial(entry, out, boundary)
            selected_entry = partial(entry_with_width, entrypoint, WORKSPACE[arm])
            with selected(selected_entry):
                captured[arm] = capture_observed(call, linked[arm], stage["launches_per_call"][arm])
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
            for arm, output in outputs.items():
                assert torch.equal(outputs["control"], output), (arm, boundary, name)
            cases[name] = {"relative_l2": errors, "rejected": rejected, "exact_across_arms": True}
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
                             for arm in WORKSPACE if arm != "control" for pos in positions)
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
        for _ in range(3):
            for arm, (replay, _) in captured.items():
                replay()
                graphs[f"{arm}_{boundary}"] = replay
            torch.npu.synchronize()
            assert all(torch.equal(out, saved_outputs[arm]) for arm, out in outputs.items())
        stage["checks"][boundary] = {"cases": cases, "output_shape": list(q.shape), "same_graph_restored": True}
        publish(result, report, "reuse_checked", {"dtype": str(dtype), "boundary": boundary, "cases": cases})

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
    publish(result, report, "reuse_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name, call in profile_calls.items():
            arm = name.rsplit("_", 1)[0]
            output = result / (name + "-PipeUtilization")
            if arm in WORKSPACE:
                selected_entry = partial(entry_with_width, entrypoint, WORKSPACE[arm])
                with selected(selected_entry), patch.object(carried, "token_prefill_carried", linked[arm]):
                    sampled = profile(output, call, "PipeUtilization")
                groups = sampled["groups"]
                expected_launches = 3 * stage["launches_per_call"][arm]
                for kernel in ("token_prefill_carried", "token_prefill_pairs", "check_causal_mass"):
                    assert groups[kernel]["count"] == expected_launches, (arm, kernel, groups[kernel]["count"])
                assert not {"pack_query", "pack_query_scales", "pack_scales_by_block"}.intersection(groups)
                if name.endswith("_update"):
                    assert groups["quantize_write_tile"]["count"] == 6
            else:
                sampled = profile(output, call, "PipeUtilization")
            stage["profiles"][name] = sampled
    stage["completed"] = True
    publish(result, report, "reuse_completed", {"dtype": str(dtype)})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    hashes = {arm: digest(binary) for arm, binary in BINARIES.items()}
    for arm, expected in BINARY_HASHES.items():
        assert hashes[arm] == expected, arm
    entrypoint = load_entry()
    report = {"device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA,
              "prefix_binary_sha256": hashes, "entry_sha256": digest(ENTRY), "workspace_tiles": WORKSPACE,
              "flexible_ir_sha256": digest(Path("/result/prefix-flex.mlir")),
              "raw_guard_sha256": digest(Path("/result/guard_qscale_direct.py")), "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run_dtype(args.output, report, args.fixture, dtype, entrypoint)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
