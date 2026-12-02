"""Isolate the cost of writing dequantized FP16 instead of NR64 probability codes."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError, MLIRCompilationError

from probe_nr64_prefix_bounds import WIDTH, fixtures
from profile_av_qdq import digest, profile
from profile_nr64_graph import build_graph
from profile_p_pack import timed_arms
from quant_attention import softmax as current
from quant_attention.reference import log2_softmax_reference, relative_l2
from quant_attention.tensors import dequantize_rows, quantize_rows


SOURCE_SHA256 = "64c665591f345359e29a09e78350708a21318ce39d99eae8f23f803284800b34"


@triton.jit
def _unpack_nr64_probability(codes_ptr, output_ptr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    codes = tl.load(codes_ptr + offset)
    tl.store(output_ptr + offset, codes.to(tl.float32) * (1.0 / 255.0))


@triton.jit
def _probe_fp16_scale(output):
    code = tl.arange(0, 256)
    decoded = code.to(tl.float16) * tl.full((), 1.0 / 255.0, tl.float16)
    tl.store(output + code, decoded)


def make_variant(root, name, output_codes):
    source = Path(current.__file__).read_text()
    start = source.index("@triton.jit\ndef _nr64_write_zeros")
    stop = source.index("@triton.jit\ndef _weights(", start)
    kernel = source[start:stop]
    old = "    values = (probability.to(tl.float32) * (1.0 / 255.0)).to(tl.float16)\n    tl.store(output, values)"
    assert kernel.count(old) == 1
    if output_codes:
        kernel = kernel.replace(old, "    tl.store(output, probability.to(tl.uint8))")
        kernel = kernel.replace(
            "zero = tl.full((8192,), 0, tl.float16)", "zero = tl.full((8192,), 0, tl.uint8)",
        )
        fallback = "    else:\n        _nr64_fused_row(codes_ptr, scales_ptr, seeds_ptr, out_ptr, WIDTH, TILE, REUSE_CODES)"
        # This diagnostic is launched only with finite, nonnegative scales.
        kernel = kernel.replace(fallback, "")
    else:
        kernel = kernel.replace(
            old, "    values = probability.to(tl.float16) * tl.full((), 1.0 / 255.0, tl.float16)\n"
            "    tl.store(output, values)",
        )
    target = root / f"softmax_nr64_{name}.py"
    target.write_text(source[:start] + kernel + source[stop:])
    spec = importlib.util.spec_from_file_location(f"quant_attention.softmax_nr64_{name}", target)
    variant = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(variant)
    return target, variant


@torch.inference_mode()
def main(root):
    root.mkdir()
    assert digest(Path(current.__file__)) == SOURCE_SHA256
    uint8_path, variant = make_variant(root, "uint8", output_codes=True)
    fp16_path, fp16_variant = make_variant(root, "fp16_scale", output_codes=False)
    dense_values = torch.empty(256, device="npu", dtype=torch.float16)
    _probe_fp16_scale[(1,)](dense_values, num_warps=4, multibuffer=False)
    dense_values = dense_values.cpu().float()
    all_codes = torch.arange(256, dtype=torch.float32)
    expected_dense = (all_codes / 255).half().float()
    assert torch.equal((dense_values * 255).round(), all_codes)
    pointwise = (dense_values[1:] - expected_dense[1:]).abs() / expected_dense[1:]
    assert pointwise.max().item() < 0.01
    report = {
        "device": torch.npu.get_device_name(),
        "baseline_sha256": SOURCE_SHA256,
        "variant_sha256": {"direct_u8": digest(uint8_path), "fp16_scale": digest(fp16_path)},
        "all_probability_codes": {
            "code_mismatches": 0,
            "value_mismatches": int(dense_values.ne(expected_dense).count_nonzero().item()),
            "max_pointwise_relative_error": pointwise.max().item(),
        },
        "variants": {
            "direct_u8": "uint8 output, excludes conversion",
            "u8_to_fp16": "uint8 output then conversion, includes both kernels",
            "fp16_scale": "dequantize directly using the half-precision reciprocal of 255",
        },
        "cases": {},
    }

    def save():
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    for name, logits in fixtures():
        quant = quantize_rows(logits.to("npu"), 8)
        assert bool((torch.isfinite(quant.scales) & (quant.scales >= 0)).all())
        fp16 = dequantize_rows(quant).half()
        expected = log2_softmax_reference(quant, nr64=True, output_dtype=torch.float16)
        expected_codes = (expected.float() * 255.0).round().to(torch.uint8)
        out = torch.empty_like(expected)
        vendor_out = torch.empty_like(expected)
        codes = torch.empty_like(expected_codes)
        seeds = current._nr64_seeds(quant.codes.device)

        def direct():
            variant._nr64_resident_early[(quant.scales.numel(), 1, 1)](
                quant.codes, quant.scales, seeds, codes, WIDTH, 8192, True,
                num_warps=4, multibuffer=False,
            )
            return codes

        def unpack():
            direct()
            _unpack_nr64_probability[(out.numel() // 4096, 1, 1)](
                codes, out, 4096, num_warps=4, multibuffer=False,
            )
            return out

        arms = {
            "current": (lambda: current.log2_softmax(quant, nr64=True, out=out), out, expected),
            "direct_u8": (direct, codes, expected_codes),
            "fp16_scale": (lambda: fp16_variant.log2_softmax(quant, nr64=True, out=out), out, expected),
            "u8_to_fp16": (unpack, out, expected),
            "cann_fp16": (
                lambda: torch.ops.aten._softmax.out(fp16, -1, False, out=vendor_out),
                vendor_out, None,
            ),
        }
        graphs = {}
        point = {"bitwise_equal": {}}
        report["cases"][name] = point
        for arm, (call, dest, reference) in arms.items():
            try:
                assert call() is dest
                torch.npu.synchronize()
                if reference is not None and arm != "fp16_scale":
                    assert torch.equal(dest, reference), (name, arm)
                graph = build_graph(call, dest, 16)
                if arm == "fp16_scale":
                    error = relative_l2(dest, reference)
                    assert error < 0.01 and torch.equal(
                        (dest.float() * 255).round().to(torch.uint8), expected_codes,
                    ), (name, arm, error)
                    point["fp16_scale_relative_l2"] = error
                elif reference is not None:
                    assert torch.equal(dest, reference), (name, arm, "ACLGraph")
            except (CompilationError, MLIRCompilationError, RuntimeError, AssertionError) as error:
                if arm in ("cann_fp16", "current"):
                    raise
                point.setdefault("rejected", {})[arm] = str(error)[:1500]
                continue
            if reference is not None:
                point["bitwise_equal"][arm] = torch.equal(dest, reference)
            graphs[arm] = graph.replay

        samples = timed_arms(graphs, rounds=24)
        point["graph_event_samples_ms"] = samples
        point["aclgraph_us"] = {arm: median(values) * 1000 / 16 for arm, values in samples.items()}
        print("NR64_OUTPUT_FORMAT", name, json.dumps(point["aclgraph_us"]), flush=True)
        if name == "broad":
            point["profiles"] = {}
            for arm in ("current", "direct_u8", "fp16_scale"):
                if arm not in graphs:
                    continue
                try:
                    point["profiles"][arm] = profile(
                        root, arm, "PipeUtilization", arms[arm][0], "_nr64_resident_early",
                    )
                except (ValueError, RuntimeError, AssertionError) as error:
                    point["profiles"][arm] = {"error": str(error)[:500]}
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.out)
