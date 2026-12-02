"""Measure the exact INT16 weight computation and its preparation on the real fixtures."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from fixed_weights import check_codes, nr64_fixed, nr64_hybrid, plan_weights
from probe_nr64_prefix_bounds import ROWS, WIDTH, fixtures
from profile_av_qdq import digest, profile
from profile_nr64_graph import build_graph
from profile_p_pack import timed_arms
from quant_attention import softmax as old
from quant_attention.reference import log2_softmax_reference, relative_l2
from quant_attention.tensors import QuantizedRows, dequantize_rows, quantize_rows
from verify_nr64_fp16_scale import cutoff_rows


BASE = "ab45a3101968e7ea44ef197dcae3dbdd73897d235bbb993e8029ce2d33bb1f17"
OPTIONS = {"num_warps": 4, "multibuffer": False}


def publish(root, record):
    (root / "report.json").write_text(json.dumps(record, indent=2) + "\n")


def check_all_codes(quant, plans):
    rows = plans.shape[0]
    values = torch.empty((rows, 256), dtype=torch.float16, device=plans.device)
    check_codes[(rows, 1, 1)](plans, values, **OPTIONS)
    spec = plans.cpu().long()
    active = spec[:, 0] != 0
    maximum = quant.codes.cpu().int().amax(dim=1)
    assert torch.equal(maximum[active].long(), spec[active, 1])
    distance = torch.arange(256)[None, :]
    exponent = ((distance * (quant.scales.cpu()[:, None] * 1.4426950408889634)) + .5).floor()
    expected = (1 << (15 - exponent.int().clamp(0, 15))).half()
    valid = active[:, None] & (distance <= maximum[:, None] + 128)
    wrong = int((values.cpu()[valid] != expected[valid]).sum())
    assert wrong == 0, wrong
    return {"rows": int(active.sum()), "weight_pairs_checked": int(valid.sum()), "weight_differences": wrong}


def arms_for(quant, out, plan):
    count = plan.shape[0]
    seeds = old._nr64_seeds(quant.codes.device)
    prepare = partial(plan_weights[(count, 1, 1)], quant.codes, quant.scales, plan, **OPTIONS)
    inline = partial(nr64_hybrid[(count, 1, 1)], quant.codes, quant.scales, seeds, out, **OPTIONS)
    prepared = partial(nr64_fixed[(count, 1, 1)], quant.codes, quant.scales, seeds, plan, out, False, **OPTIONS)

    def total():
        prepare()
        prepared()

    return prepare, {"prepared": prepared, "with_preparation": total, "inline": inline}


@torch.inference_mode()
def main(out):
    out.mkdir()
    torch.npu.set_device(0)
    assert digest(Path(old.__file__)) == BASE
    report = {"device": torch.npu.get_device_name(), "baseline_sha256": BASE,
              "source_sha256": digest(Path(__file__).with_name("fixed_weights.py")), "distributions": {}}
    active = {"prepared", "inline"}
    preserved = {}
    for name, logits in fixtures():
        data = quantize_rows(logits.npu(), 8)
        frozen = dequantize_rows(data).half()
        expected = log2_softmax_reference(data, nr64=True, output_dtype=torch.float16)
        result = torch.empty_like(frozen)
        native_out = torch.empty_like(frozen)
        plans = torch.empty((ROWS, 16), dtype=torch.int32, device="npu")
        prepare, candidates = arms_for(data, result, plans)
        prepare()
        point = report["distributions"][name] = {"eligible": check_all_codes(data, plans), "checks": {}}
        print("NR64_Q11_DISPATCH_PLAN", name, json.dumps(point["eligible"]), flush=True)
        publish(out, report)
        current = partial(old.log2_softmax, data, nr64=True, out=result)
        native = partial(torch.ops.aten._softmax.out, frozen, -1, False, out=native_out)
        golden = old.log2_softmax(data, nr64=True)
        runs = {"current": current, "cann_fp16": native}
        for mode in sorted(active):
            try:
                candidates[mode]()
                error = relative_l2(result, expected)
                assert torch.equal(result, golden) and error < 0.01
                point["checks"][mode] = {"bitwise_current": True, "same_rule_l2": error}
                runs[mode] = candidates[mode]
                if mode == "prepared":
                    runs["with_preparation"] = candidates["with_preparation"]
            except Exception as exc:
                point["checks"][mode] = {"error": f"{type(exc).__name__}: {exc}"[-4500:]}
                active.remove(mode)
            publish(out, report)
            print("NR64_Q11_DISPATCH_CHECK", name, mode, json.dumps(point["checks"][mode])[:700], flush=True)
        graphs = {arm: build_graph(run, native_out if arm == "cann_fp16" else result, 16).replay
                  for arm, run in runs.items()}
        samples = timed_arms(graphs, rounds=24)
        point["samples_ms"] = samples
        point["median_us"] = {arm: median(values) * 1000.0 / 16 for arm, values in samples.items()}
        print("NR64_Q11_DISPATCH_LATENCY", name, json.dumps(point["median_us"]), flush=True)
        publish(out, report)
        plan_graph = build_graph(prepare, plans, 16)
        plan_samples = timed_arms({"plan": plan_graph.replay}, rounds=16)["plan"]
        point["plan_us"] = median(plan_samples) * 1000.0 / 16
        publish(out, report)
        if name == "broad":
            point["profiles"] = {}
            for mode in ("current", *sorted(active)):
                marker = {"current": "_nr64_resident_sparse_dispatch", "prepared": "nr64_fixed", "inline": "nr64_hybrid"}[mode]
                point["profiles"][mode] = profile(out, "broad_" + mode, "PipeUtilization", runs[mode], marker)
                publish(out, report)
        preserved[name] = data
    if active:
        source = preserved["broad"]
        data = QuantizedRows(source.codes.clone(), source.scales.clone(), WIDTH, 8)
        result = torch.empty_like(source.codes, dtype=torch.float16)
        plans = torch.empty((ROWS, 16), dtype=torch.int32, device="npu")
        _, candidates = arms_for(data, result, plans)
        tested = []
        for arm in sorted(active):
            run = candidates["with_preparation" if arm == "prepared" else arm]
            graph = build_graph(run, result, 1)
            for name, item in preserved.items():
                data.codes.copy_(item.codes)
                data.scales.copy_(item.scales)
                graph.replay()
                assert torch.equal(result, old.log2_softmax(data, nr64=True)), (arm, name)
            tested.append(arm)
        report["graph_changed_input"] = tested
        quant = cutoff_rows(8)
        target = torch.empty_like(quant.codes, dtype=torch.float16)
        plans = torch.empty((len(quant.scales), 16), dtype=torch.int32, device="npu")
        for name, values in (("cutoff", quant), ("unusual_scale", QuantizedRows(
                quant.codes, torch.tensor([float("inf"), float("nan"), -0.01, 0.0], device="npu"), WIDTH, 8))):
            _, candidates = arms_for(values, target, plans)
            expected = old.log2_softmax(values, nr64=True)
            for arm in active:
                candidates["with_preparation" if arm == "prepared" else arm]()
                assert torch.allclose(target, expected, rtol=0.0, atol=0.0, equal_nan=True), (arm, name)
            report[name] = sorted(active)
    publish(out, report)
    print("NR64_Q11_DISPATCH_DONE", sorted(active), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
