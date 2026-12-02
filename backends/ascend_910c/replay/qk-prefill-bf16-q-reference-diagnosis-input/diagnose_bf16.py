"""Separate Q quantization differences from the paged Attention computation."""
import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

import verify_kv_head_dispatch_full as base


def q_delta(query, current, reference, position):
    src = query[position].cpu().float()
    codes = current.codes[position].cpu()
    target = reference.codes[position].cpu()
    scales = current.scales[position].cpu()
    expected = reference.scales[position].cpu()
    diff = codes != target
    midpoint = (2 * src.abs() == src.abs().amax(dim=-1, keepdim=True)) & (src != 0)
    return {"code_mismatches": int(diff.sum()), "at_half_max": int((diff & midpoint).sum()),
            "scale_mismatches": int((scales != expected).sum()),
            "max_scale_rel": float(((scales - expected).abs() / expected).max())}


@torch.inference_mode()
def run(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    assert base.digest(args.fixture) == base.FIXTURE_SHA
    assert base.digest(base.VENDOR_Q_PROOF) == base.VENDOR_Q_SHA
    dtype = torch.bfloat16
    (q, k, v), (table, lengths, offsets, slots), scales, _, storage, (_, kc, vc) = base.setup(args.fixture, dtype)
    links = args.output / "links"
    links.mkdir()
    linked = base.make_linkers(links, dtype)
    native = base.NativeQueryQuantizer(dtype, links)
    start = base.KEYS - base.QUERY
    rows = base.QUERY * 16
    module = base.load_entry(Path("/result/attention_sparse_fallback.py"), "sparse")
    selector = partial(base.entry_with_width, module.npu_paired_paged_prefill, base.TILES, True)
    q_results = {}
    outputs = {arm: torch.empty_like(q) for arm in base.WORKSPACE}

    def quantize(arm, query):
        if arm == "control":
            result = base.cache._empty_token_rows(query, 8)
            native[(rows // 32, 1, 1)](
                query, result.codes, result.scales, rows, *query.stride()[:2], 16, 128, 32, 0,
                num_warps=4, multibuffer=False,
            )
        else:
            codes, q_scale = torch_npu.npu_dynamic_quant(query.view(rows, 128))
            base.fix_zero_scales[(rows // 1024, 1, 1)](q_scale, 1024, num_warps=4, multibuffer=False)
            result = base.cache.QuantizedRows(codes.view_as(query), q_scale.view(query.shape[:2]), 128, 8)
        q_results[arm] = result
        return result

    def op(arm):
        append = partial(base.append_joint, partial(quantize, arm))
        with patch.object(base.cache, "quantize_qkv_to_paged", append):
            return base.vllm_ascend.forward_reserved_paged(
                q, k[start:], v[start:], storage, table, lengths, offsets, slots[start:], outputs[arm],
                num_actual_tokens=base.QUERY, max_query_len=base.QUERY, max_seq_len=base.KEYS,
                scale=base.SCALE, bits=8, carry_pv=True, pv_int8=False, paired_pv=True,
                running_max=True, value_head_scales=scales,
            )

    captured = {}
    for arm in base.WORKSPACE:
        with base.selected(selector):
            captured[arm] = base.observe_fused_flags(partial(op, arm), linked[arm], module, 1)

    def attention_reference(rows):
        return base.causal_reference(rows, kc, vc, table, scales, base.KEYS, dtype)

    report = {"fixture_sha256": base.FIXTURE_SHA, "dtype": str(dtype),
              "entry_sha256": base.digest(Path(module.__file__)),
              "binary_sha256": base.digest(base.mixed_object(dtype)), "cases": {}}
    position = (slice(0, 25 * 64), slice(0, 2))
    original = q[position].clone()

    for case in ("nominal", "twenty_five_rejections_in_one_worker", "restored_same_graph"):
        if case == "twenty_five_rejections_in_one_worker":
            q[position].mul_(1024)
        elif case == "restored_same_graph":
            q[position].copy_(original)
        for graph, _ in captured.values():
            graph()
        torch.npu.synchronize()
        ref_codes, ref_scales = base.quantize_reference(q)
        q_ref = base.cache.QuantizedRows(ref_codes.to(q.device), ref_scales.to(q.device), 128, 8)
        ref, ref_flags = attention_reference(q_ref)
        evidence = {"pytorch_rejections": int((~ref_flags.bool().all(dim=-1)).sum().item()), "arms": {}}
        for arm, result in outputs.items():
            actual_q = q_results[arm]
            actual_ref, actual_flags = attention_reference(actual_q)
            measures = {
                "relative_l2_complete_pytorch": base.relative_l2(result, ref),
                "relative_l2_attention_from_same_q": base.compare(result, actual_ref, captured[arm][1], actual_flags),
                "relative_l2_reference_change_from_q": base.relative_l2(actual_ref, ref),
                "flags_exact_pytorch": torch.equal(captured[arm][1], ref_flags),
                "q_all": q_delta(q, actual_q, q_ref, (slice(None), slice(None))),
                "q_stress_region": q_delta(q, actual_q, q_ref, position),
            }
            if case == "twenty_five_rejections_in_one_worker":
                code_only, _ = attention_reference(replace(q_ref, codes=actual_q.codes))
                scale_only, _ = attention_reference(replace(q_ref, scales=actual_q.scales))
                measures["relative_l2_change_codes_only"] = base.relative_l2(code_only, ref)
                measures["relative_l2_change_scales_only"] = base.relative_l2(scale_only, ref)
            evidence["arms"][arm] = measures
        report["cases"][case] = evidence
        base.publish(args.output, report, "q_reference_diagnosis", {"case": case, **evidence})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    run(cli.parse_args())
