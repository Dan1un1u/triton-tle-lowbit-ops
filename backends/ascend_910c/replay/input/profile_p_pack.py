"""Measure probability-pack alternatives with a frozen paged INT8 attention input."""

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import traceback

import torch
import triton

from profile_av_qdq import artifacts, CONFIG, digest, profile, publish, SOURCE_SHA
from profile_av_value_sum import restore_tensor
from quant_attention import attention
from quant_attention.reference import attention_reference, relative_l2
from quant_attention.tensors import QuantizedRows


ARMS = {
    "baseline": (False, False),
    "vector_cast": (True, False),
    "vector_nz": (False, True),
    "vector_cast_nz": (True, True),
}
PACK_LINE = "p_codes = (probabilities - 128.0).to(tl.int8)"
VECTOR_LINE = "p_codes = (probabilities - 128.0).to(tl.float16).to(tl.int8)"


def load_inputs(prior):
    previous = json.loads((prior / "report.json").read_text())
    snapshot = prior / "replay-inputs.pt"
    assert digest(snapshot) == previous["launch"]["snapshot_sha256"]
    assert digest(Path(attention.__file__)) == SOURCE_SHA
    saved = torch.load(snapshot, map_location="cpu", weights_only=True)
    slots = {name: i for i, name in enumerate(saved["names"])}
    assert saved["grid"] == (128, 16, 1)
    assert saved["options"] == {"num_warps": 4, "num_stages": 2}
    for name, expected in {"BLOCK_K": 128, "BLOCK_Q": 64, "PAGE_SIZE": 128,
                           "QUERIES": 8192, "KEYS": 32768, "PAGED": True,
                           "LOG2_GRID": False, "PACKED": False,
                           "REUSE_VALUE_SUMS": False}.items():
        assert saved["slots"][slots[name]]["scalar"] == expected, name
    return saved, slots, previous


def bind(saved, slots, prefix=0):
    specs = saved["tensors"]
    if prefix:
        specs = [spec.copy() for spec in specs]
        prefix_values = {"lengths_ptr": [prefix * 128 + 64], "offsets_ptr": [0, 64]}
        for spec in specs:
            if spec["name"] in prefix_values:
                spec["data"] = spec["data"].new_tensor(prefix_values[spec["name"]])
    tensors = [restore_tensor(spec) for spec in specs]
    for spec, tensor in zip(specs, tensors):
        assert list(tensor.stride()) == spec["stride"], spec["name"]
    bound = [tensors[slot["tensor"]] if "tensor" in slot else slot["scalar"]
             for slot in saved["slots"]]
    bound[slots["PV_INT8"]] = True
    return bound


def kernel_for(name, work):
    vector_cast, vector_nz = ARMS[name]
    module = attention
    if vector_cast:
        source = work / "variants" / "vector_cast" / "quant_attention" / "attention.py"
        original = Path(attention.__file__).read_text()
        assert original.count(PACK_LINE) == 1
        # The centered codes already are integers in [-128, 127], exact in FP16.
        content = original.replace(PACK_LINE, VECTOR_LINE).encode()
        source.parent.mkdir(exist_ok=True, parents=True)
        if source.exists():
            assert source.read_bytes() == content
        else:
            source.write_bytes(content)
        spec = importlib.util.spec_from_file_location("quant_attention.attention_vector_cast", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    options = {"enable_nd2nz_on_vector": True} if vector_nz else {}
    return module._attention, options, digest(Path(module.__file__))


def reference_for(bound, slots):
    def get(name):
        return bound[slots[name]]

    pages = get("tables_ptr")[0].to(torch.int32).contiguous()
    assert torch.equal(pages.sort().values.cpu(), torch.arange(256, dtype=torch.int32))
    queries = get("q_ptr").transpose(0, 1).unsqueeze(0).contiguous()
    query_scales = get("qs_ptr").transpose(0, 1).unsqueeze(0).contiguous()

    def gather_pages(name):
        tensor = get(name)
        gathered = tensor.index_select(0, pages)
        return gathered.flatten(0, 1).transpose(0, 1).unsqueeze(0).contiguous()

    q = QuantizedRows(queries, query_scales, 128, 8)
    k = QuantizedRows(gather_pages("k_ptr"), gather_pages("ks_ptr"), 128, 8)
    v = QuantizedRows(gather_pages("v_ptr"), gather_pages("vs_ptr"), 128, 8)
    expected = attention_reference(q, k, v, causal=True, pv_int8=True,
                                   block_keys=128, row_chunk=64, output_dtype=torch.float16)
    return expected.transpose(1, 2).reshape_as(get("output_ptr")).contiguous()


def timed_arms(arms, rounds=10):
    order = tuple(arms)
    for _ in range(2):
        for name in order:
            arms[name]()
    torch.npu.synchronize()
    samples = {name: [] for name in order}
    for repetition in range(rounds):
        # Counterbalance each variant's position across every two rounds.
        shift = (repetition // 2) % len(order)
        rotated = order[shift:] + order[:shift]
        for name in rotated if repetition % 2 == 0 else rotated[::-1]:
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            arms[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    return samples


def native(prior, work):
    saved, slots, previous = load_inputs(prior)
    results = work / "native"
    results.mkdir()
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    report = {"config": CONFIG, "device": torch.npu.get_device_name(), "triton": triton.__version__,
              "input_fixture": previous["launch"], "attention_only_after_qkv_prepared": True,
              "compiler": {}, "correctness": {}, "trials_failed": {}, "profiles": {}}
    publish(results, report, "p_pack_start")
    bound = bind(saved, slots)
    output = bound[slots["output_ptr"]]
    expected = reference_for(bound, slots)
    baseline_output = None
    arms = {}
    for name in ARMS:
        try:
            kernel, options, source = kernel_for(name, work)
            mono = kernel[tuple(saved["grid"])]
            launch_options = {**saved["options"], **options}

            def run(mono=mono, options=launch_options):
                return mono(*bound, **options)

            before = set(cache.glob("*/_attention.json"))
            compiled = run()
            torch.npu.synchronize()
            binary_sha = sha256(compiled.asm["npubin"]).hexdigest()
            if name == "baseline":
                target = previous["compiler"]["int8_av"]["files"][".npubin"]["sha256"]
                assert binary_sha == target, (binary_sha, target)
                baseline_output = output.clone()
            records = artifacts(cache, before)
            if records:
                record, = records
            else:
                record = {"key": str(compiled.hash), "files": {}}
            report["compiler"][name] = {**record, "binary_sha256": binary_sha,
                                        "source_sha256": source, "options": launch_options}
            error = relative_l2(output, expected)
            exact = torch.equal(output, baseline_output)
            report["correctness"][name] = {"relative_l2": error, "bitwise_equal_to_baseline": exact,
                                           "elements": output.numel()}
            assert error < 0.01, (name, error)
            arms[name] = run
            publish(results, report, "p_pack_correctness", {"arm": name, "relative_l2": error,
                                                            "bitwise_equal_to_baseline": exact})
        except Exception:
            if name == "baseline":
                raise
            report["trials_failed"][name] = traceback.format_exc()
            publish(results, report, "p_pack_failure", {"arm": name})
    assert len(arms) > 1, report["trials_failed"]
    samples = timed_arms(arms)
    report["time_ms"] = {"median": {name: median(x) for name, x in samples.items()}, "samples": samples}
    publish(results, report, "p_pack_timing", report["time_ms"]["median"])
    for metric in ("PipeUtilization", "MemoryAccess"):
        report["profiles"][metric] = {}
        for name, run in arms.items():
            report["profiles"][metric][name] = profile(results, name, metric, run, "_attention")
        publish(results, report, "p_pack_profile", {"metric": metric})
    publish(results, report, "p_pack_done")


def replay(prior, work, name, prefix):
    saved, slots, _ = load_inputs(prior)
    native_report = json.loads((work / "native" / "report.json").read_text())
    arm = native_report["compiler"][name]
    kernel, options, source_sha = kernel_for(name, work)
    assert source_sha == arm["source_sha256"]
    options = {**saved["options"], **options}
    assert options == arm["options"]
    print("P_PACK_REPLAY_START", name, prefix, flush=True)
    compiled = kernel[(1, 1, 1)](*bind(saved, slots, prefix), **options)
    torch.npu.synchronize()
    actual = sha256(compiled.asm["npubin"]).hexdigest()
    assert actual == arm["binary_sha256"], (name, actual, arm["binary_sha256"])
    print("P_PACK_REPLAY_MATCH", name, actual, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--replay", choices=tuple(ARMS))
    parser.add_argument("--prefix-tiles", type=int, default=4)
    args = parser.parse_args()
    if args.replay:
        replay(args.prior, args.work, args.replay, args.prefix_tiles)
    else:
        native(args.prior, args.work)
