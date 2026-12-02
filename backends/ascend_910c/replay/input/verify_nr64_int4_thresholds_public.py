"""Validate the packed INT4 peak reduction through the public NR64 API."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl

from probe_nr64_prefix_bounds import WIDTH, fixtures
from profile_av_qdq import digest
from profile_nr64_graph import build_graph
from profile_p_pack import timed_arms
from quant_attention import softmax as current
from quant_attention.reference import log2_softmax_reference
from quant_attention.tensors import QuantizedRows, dequantize_rows, quantize_rows


def load_staged(path):
    spec = importlib.util.spec_from_file_location("quant_attention.softmax_prefix_staged", path)
    staged = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staged)
    return staged


@triton.jit
def _threshold_probe(totals, thresholds, out, FACTOR: tl.constexpr):
    index = tl.program_id(0)
    total = tl.load(totals + index)
    value = FACTOR(total, thresholds)
    tl.store(out + index * 16, value)


def verify_threshold_values(module):
    drops = torch.tensor(module._nr64_int4_drop_points(), dtype=torch.int32)
    offsets = torch.tensor([-1, 0, 1], dtype=torch.int32)
    values = (drops[:, None] + offsets).clamp(65535, 1 << 24).reshape(-1).unique()
    expected = (values[:, None] < drops).sum(1).to(torch.int32)
    device = torch.device("npu:0")
    out = torch.empty((len(values), 16), dtype=torch.int32, device=device)
    _threshold_probe[(len(values), 1, 1)](
        values.to(device), module._nr64_int4_thresholds(device), out, module._nr64_threshold_factor,
        num_warps=4, multibuffer=False,
    )
    assert torch.equal(out[:, 0].cpu(), expected), "NR64 threshold equality boundary"
    return len(values)


def cutoff_rows(bits):
    codes = torch.full((4, WIDTH), -8, dtype=torch.int8)
    codes[:3, :511] = 7
    codes[0, 511] = 0
    codes[1, 511] = 1
    codes[2, 511] = 2
    codes[3, :500] = 7
    if bits == 4:
        nibbles = codes.to(torch.uint8) & 15
        codes = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
    scales = torch.full((len(codes),), 1 / 1.4426950408889634, dtype=torch.float32)
    return QuantizedRows(codes.to("npu"), scales.to("npu"), WIDTH, bits)


def verify_graph(staged, normal, broad):
    codes = normal.codes.clone()
    scales = normal.scales.clone()
    quant = QuantizedRows(codes, scales, WIDTH, normal.bits)
    output = torch.empty((scales.numel(), WIDTH), device="npu", dtype=torch.float16)

    staged.log2_softmax(quant, nr64=True, out=output)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        staged.log2_softmax(quant, nr64=True, out=output)
    for inputs in (normal, broad, normal):
        codes.copy_(inputs.codes)
        scales.copy_(inputs.scales)
        graph.replay()
        expected = log2_softmax_reference(inputs, nr64=True, output_dtype=torch.float16)
        assert torch.equal(output, expected), (inputs.bits, "graph replay")


@torch.inference_mode()
def main(source, root):
    root.mkdir()
    expected_baseline = "d2c7e300b67d1fbfb5cdec3aa99f25ca95f752b5594df2efec177bd1fccb987e"
    assert digest(Path(current.__file__)) == expected_baseline
    staged = load_staged(source)
    report = {
        "device": torch.npu.get_device_name(),
        "source_sha256": digest(source),
        "baseline_sha256": expected_baseline,
        "denominator_boundary_points": verify_threshold_values(staged),
        "benchmark": {},
        "edge_cases": {},
    }
    data = {}
    for label, logits in fixtures():
        for bits in (4, 8):
            quant = quantize_rows(logits.to("npu"), bits)
            fp16 = dequantize_rows(quant).half()
            expected = log2_softmax_reference(quant, nr64=True, output_dtype=torch.float16)
            out = torch.empty_like(fp16)
            vendor_out = torch.empty_like(fp16)
            name = f"{label}-int{bits}"
            arms = {
                "cann_fp16": lambda: torch.ops.aten._softmax.out(fp16, -1, False, out=vendor_out),
                "current": lambda: current.log2_softmax(quant, nr64=True, out=out),
                "staged": lambda: staged.log2_softmax(quant, nr64=True, out=out),
            }
            for arm in ("current", "staged"):
                out.fill_(float("nan"))
                assert arms[arm]() is out, (name, arm, "out identity")
                if not torch.equal(out, expected):
                    mismatch = (out != expected).reshape(-1, 2, WIDTH // 2)
                    first = (out != expected).nonzero()[0].tolist()
                    raise AssertionError((name, arm, mismatch.sum((0, 2)).tolist(),
                                          first, out[tuple(first)].item(), expected[tuple(first)].item()))
            samples = timed_arms(arms, rounds=24)
            point = {"samples_ms": samples, "median_ms": {a: median(v) for a, v in samples.items()}}
            replays = {}
            for arm, run in arms.items():
                graph = build_graph(run, vendor_out if arm == "cann_fp16" else out, 16)
                if arm != "cann_fp16":
                    assert torch.equal(out, expected), (name, arm, "timed graph")
                replays[arm] = graph.replay
            graph_samples = timed_arms(replays, rounds=24)
            point["graph_event_samples_ms"] = graph_samples
            point["aclgraph_16_us_per_call"] = {a: median(v) * 1000 / 16 for a, v in graph_samples.items()}
            report["benchmark"][name] = point
            if label in ("normal", "broad"):
                data[bits, label] = quant
            print("NR64_PUBLIC_CASE_OK", name, json.dumps(point["aclgraph_16_us_per_call"]), flush=True)

    for bits in (4, 8):
        quant = cutoff_rows(bits)
        expected = log2_softmax_reference(quant, nr64=True, output_dtype=torch.float16)
        assert torch.equal(staged.log2_softmax(quant, nr64=True), expected)
        out = torch.full((expected.numel() + 2,), -17, device="npu", dtype=torch.float16)
        view = out[1:-1].view_as(expected)
        assert view.data_ptr() % 64
        assert staged.log2_softmax(quant, nr64=True, out=view) is view
        assert torch.equal(view, expected) and out[0].item() == out[-1].item() == -17
        lengths = torch.tensor([0, 16383, 32767, WIDTH], device="npu", dtype=torch.int32)
        for dtype in (torch.float16, torch.bfloat16):
            expected = log2_softmax_reference(quant, nr64=True, lengths=lengths, output_dtype=dtype)
            actual = staged.log2_softmax(quant, nr64=True, lengths=lengths, output_dtype=dtype)
            assert torch.equal(actual, expected), (bits, dtype, "masked")
        verify_graph(staged, data[bits, "normal"], data[bits, "broad"])
        reserved = torch.tensor([float("inf"), float("nan"), -0.01, 0.0], device="npu")
        legacy_inputs = QuantizedRows(quant.codes, reserved, WIDTH, bits)
        prior = current.log2_softmax(legacy_inputs, nr64=True)
        actual = staged.log2_softmax(legacy_inputs, nr64=True)
        assert torch.allclose(actual, prior, rtol=0.0, atol=0.0, equal_nan=True), (bits, "unusual scale")
        report["edge_cases"][str(bits)] = [
            "cutoff", "unaligned", "masked", "bfloat16", "graph_replay", "unusual_scale",
        ]
        print("NR64_PUBLIC_EDGES_OK", bits, flush=True)
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.out)
