"""Profile FP16 and INT8 PV with identical prepared, paged INT8 Q/K/V."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton

from quant_attention import attention
from quant_attention.benchmark import make_paged_candidate
from quant_attention.reference import attention_reference, relative_l2
from quant_attention.tensors import quantize_rows


CONFIG = dict(device="npu", operator="attention", bits=8, batch=1, heads=16, kv_heads=2,
              queries=8192, keys=32768, dim=128, paged=True, include_kv_update=False,
              page_size=128, block_queries=64, block_keys=128, keys_per_split=None,
              ungrouped_decode=False, fp16_pv=False, log2=False, reuse_value_sums=False,
              stage_active_kv=False)
SOURCE_SHA = "5586baa62651614d3b0ca745691a3d4008b1154ef52f4e421b58ef8dfccd4dd1"
VARIANTS = {"fp16_av": False, "int8_av": True}
SEED = 20261128
INPUT_POINTERS = {"q_ptr", "k_ptr", "v_ptr", "qs_ptr", "ks_ptr", "vs_ptr",
                  "tables_ptr", "lengths_ptr", "offsets_ptr"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def publish(root, payload, stage, data=None):
    tmp = root / "report.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(root / "report.json")
    print("AV_QDQ", stage, json.dumps(data or {}), flush=True)


class CaptureAttention:
    def __init__(self, kernel):
        self.kernel = kernel
        self.call = None

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def invoke(*args, **kwargs):
            result = launch(*args, **kwargs)
            self.call = (tuple(grid), args, kwargs)
            return result

        return invoke


def snapshot(root, kernel, calls):
    fp_grid, fp_args, fp_options = calls["fp16_av"]
    int_grid, int_args, int_options = calls["int8_av"]
    names = kernel.arg_names[:len(fp_args)]
    assert fp_grid == int_grid == (128, 16, 1) and fp_options == int_options
    assert len(fp_args) == len(int_args) == len(names)
    difference = [name for name, l, r in zip(names, fp_args, int_args)
                  if (l is not r if isinstance(l, torch.Tensor) else l != r)]
    assert difference == ["PV_INT8"], difference
    aliases, tensors, slots = {}, [], []
    hashes = {}
    for name, item in zip(names, fp_args):
        if not isinstance(item, torch.Tensor):
            slots.append({"scalar": item})
            continue
        ident = id(item)
        if ident not in aliases:
            data = item.detach().cpu().contiguous() if name in INPUT_POINTERS else None
            aliases[ident] = len(tensors)
            tensors.append({"name": name, "data": data, "shape": list(item.shape),
                            "stride": list(item.stride()), "dtype": str(item.dtype).split(".")[-1],
                            "original_mod_256": item.data_ptr() % 256})
            if data is not None:
                hashes[name] = sha256(data.numpy().tobytes()).hexdigest()
        slots.append({"tensor": aliases[ident]})
    assert set(hashes) == INPUT_POINTERS, hashes.keys()
    torch.save({"tensors": tensors, "slots": slots, "names": names, "grid": fp_grid,
                "options": fp_options}, root / "replay-inputs.pt")
    return {"grid": fp_grid, "differing_argument": difference, "shared_input_sha256": hashes,
            "snapshot_sha256": digest(root / "replay-inputs.pt"),
            "tensor_layout": [{k: v for k, v in spec.items() if k != "data"} for spec in tensors]}


def artifacts(cache, previous):
    records = []
    for meta in sorted(set(cache.glob("*/_attention.json")) - previous):
        record = {"key": meta.parent.name, "files": {}}
        for path in sorted(meta.parent.glob("_attention.*")):
            if path.suffix in (".npubin", ".json", ".bcmlir", ".ttir"):
                record["files"][path.suffix] = {"sha256": digest(path), "bytes": path.stat().st_size}
        assert ".npubin" in record["files"] and ".bcmlir" in record["files"], record
        records.append(record)
    return records


def paired_times(arms):
    for _ in range(2):
        for run in arms.values():
            run()
    torch.npu.synchronize()
    samples = {name: [] for name in arms}
    for repeat in range(10):
        order = tuple(arms)
        if repeat % 2:
            order = order[::-1]
        for name in order:
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            arms[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    return samples


def profile(root, name, metric, run, expected_op):
    p = torch_npu.profiler
    directory = root / "traces" / metric / name
    directory.mkdir(parents=True)
    conf = p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level2,
        aic_metrics=getattr(p.AiCMetrics, metric), data_simplification=False)
    with p.profile(activities=[p.ProfilerActivity.NPU, p.ProfilerActivity.CPU],
                   on_trace_ready=p.tensorboard_trace_handler(str(directory)),
                   experimental_config=conf) as record:
        for _ in range(3):
            run()
            torch.npu.synchronize()
            record.step()
    trace, = directory.rglob("kernel_details.csv")
    with trace.open() as file:
        matches = [row for row in csv.DictReader(file) if expected_op in row["Name"]]
    assert len(matches) == 3, ([row["Name"] for row in matches], trace)
    keys = [key for key in matches[0] if key.startswith(("aic_", "aiv_")) or key in (
        "Duration(us)", "Block Num", "Mix Block Num", "cube_utilization(%)")]
    counters = {}
    for key in keys:
        try:
            counters[key] = median(float(row[key]) for row in matches)
        except ValueError:
            pass
    return {"csv": str(trace.relative_to(root)), "sha256": digest(trace), "kernel": matches[0]["Name"],
            "accelerator": matches[0]["Accelerator Core"], "metrics": counters}


def native(root):
    root.mkdir(parents=True, exist_ok=False)
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    assert digest(Path(attention.__file__)) == SOURCE_SHA
    args = argparse.Namespace(**CONFIG)
    report = {"config": CONFIG, "device": torch.npu.get_device_name(), "triton": triton.__version__,
              "source_sha256": SOURCE_SHA, "seed": SEED, "attention_only_after_qkv_prepared": True,
              "line_info_disabled_env": os.environ.get("TRITON_DISABLE_LINE_INFO"), "compiler": {},
              "correctness": {}, "profiles": {}}
    publish(root, report, "start")
    rng = torch.Generator().manual_seed(SEED)
    shapes = ((args.batch, args.heads, args.queries, args.dim),) + (
        (args.batch, args.kv_heads, args.keys, args.dim),) * 2
    fp = tuple(torch.randn(shape, generator=rng).to(device=args.device, dtype=torch.float16) for shape in shapes)
    run, baseline = make_paged_candidate(args, rng, fp)
    rows = tuple(quantize_rows(value, bits=8) for value in fp)
    kernel = attention._attention

    def arm(pv_int8):
        args.fp16_pv = not pv_int8
        return run()

    calls = {}
    for name, mode in VARIANTS.items():
        previous = set(cache.glob("*/_attention.json"))
        capture = CaptureAttention(kernel)
        attention._attention = capture
        try:
            output = arm(mode).clone()
        finally:
            attention._attention = kernel
        torch.npu.synchronize()
        assert capture.call is not None
        calls[name] = capture.call
        record, = artifacts(cache, previous)
        report["compiler"][name] = record
        expected = attention_reference(*rows, causal=True, pv_int8=mode, block_keys=args.block_keys,
                                       row_chunk=64, output_dtype=torch.float16)
        expected = expected.transpose(1, 2).reshape_as(output)
        error = relative_l2(output, expected)
        assert error < 0.01, (name, error)
        report["correctness"][name] = {"relative_l2": error, "elements": output.numel()}
        publish(root, report, "correctness", {"arm": name, "relative_l2": error})
        del output, expected
    report["launch"] = snapshot(root, kernel, calls)
    del rows
    arms = {"cann_fp16": baseline,
            **{name: (lambda mode=mode: arm(mode)) for name, mode in VARIANTS.items()}}
    samples = paired_times(arms)
    report["time_ms"] = {"median": {name: median(x) for name, x in samples.items()}, "samples": samples}
    publish(root, report, "timing", report["time_ms"]["median"])
    for metric in ("PipeUtilization", "MemoryAccess", "ResourceConflictRatio"):
        report["profiles"][metric] = {}
        for name in VARIANTS:
            evidence = profile(root, name, metric, arms[name], "_attention")
            report["profiles"][metric][name] = evidence
            publish(root, report, "profile", {"arm": name, "metric": metric,
                                            "duration_us": evidence["metrics"]["Duration(us)"]})
    publish(root, report, "done")


def replay(root, mode, prefix_tiles):
    assert digest(Path(attention.__file__)) == SOURCE_SHA
    original = json.loads((root / "report.json").read_text())
    snap_path = root / "replay-inputs.pt"
    assert digest(snap_path) == original["launch"]["snapshot_sha256"]
    saved = torch.load(snap_path, map_location="cpu", weights_only=True)
    assert saved["options"] == {"num_warps": 4, "num_stages": 2}
    recovered = []
    for spec in saved["tensors"]:
        data, name = spec["data"], spec["name"]
        if prefix_tiles:
            if name == "lengths_ptr":
                data = torch.tensor([prefix_tiles * CONFIG["block_keys"] + CONFIG["block_queries"]],
                                    dtype=data.dtype)
            elif name == "offsets_ptr":
                data = torch.tensor([0, CONFIG["block_queries"]], dtype=data.dtype)
        if data is None:
            restored = torch.empty_strided(spec["shape"], spec["stride"], device="npu",
                                           dtype=getattr(torch, spec["dtype"]))
        elif list(data.stride()) == spec["stride"]:
            restored = data.to("npu")
        else:
            size = 1 + sum((n - 1) * s for n, s in zip(spec["shape"], spec["stride"]))
            backing = torch.zeros(size, dtype=data.dtype)
            backing.as_strided(spec["shape"], spec["stride"]).copy_(data)
            restored = backing.to("npu").as_strided(spec["shape"], spec["stride"])
        assert list(restored.stride()) == spec["stride"], (name, restored.stride(), spec["stride"])
        recovered.append(restored)
    bound = [recovered[spec["tensor"]] if "tensor" in spec else spec["scalar"] for spec in saved["slots"]]
    bound[saved["names"].index("PV_INT8")] = VARIANTS[mode]
    print("AV_QDQ_REPLAY_START", mode, prefix_tiles, flush=True)
    compiled = attention._attention[(1, 1, 1)](*bound, **saved["options"])
    torch.npu.synchronize()
    binary = compiled.asm["npubin"]
    actual = sha256(binary).hexdigest()
    expected = original["compiler"][mode]["files"][".npubin"]["sha256"]
    assert actual == expected, (mode, actual, expected)
    print("AV_QDQ_REPLAY_MATCH", mode, actual, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--replay", choices=tuple(VARIANTS))
    cli.add_argument("--prefix-tiles", type=int, default=0)
    options = cli.parse_args()
    if options.replay:
        replay(options.out, options.replay, options.prefix_tiles)
    else:
        native(options.out)
