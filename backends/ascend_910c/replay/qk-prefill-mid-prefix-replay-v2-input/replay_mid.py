"""Replay 16K/24K snapshots through the validated 32K mixed-kernel ABI."""
import argparse
import ast
from collections import defaultdict
from functools import partial
import gc
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch_npu

from replay_fallback import HEADS, KV_HEADS, N, PAGE, POOL, Q, SCALE, Replay, capture, digest, graph_samples
from resident_value import ResidentValue
from verify_resident import LinkedPrefix, NativeQueryQuantizer, ResidentPoolSource, load_entry
import resident_key


BINARY = Path("/packed-physical/wide-bf16.o")
BINARY_ID = "64e007f7f6eee51cc9726e2909c75cde75ba500634dd7e6f99b2ca528587bbd4"
CONTEXTS = (16384, 24576)
ROUNDS = 48
TILES = (0, 4096, 8128)


class MidReplay(Replay):
    def __init__(self, sample, root, support):
        self.context, self.rank = sample["context"], sample["rank"]
        self.q = sample["query"].npu()
        self.k = sample["key"].npu()
        self.v = sample["value"].npu()
        self.offset = self.context - Q
        self.pages = sample["table"].long().contiguous()
        assert self.pages.numel() == self.pages.unique().numel() == self.context // PAGE
        slots = (self.pages[:, None] * PAGE + torch.arange(PAGE)).flatten()
        assert slots[-Q:].equal(sample["slots"].long())
        self.slots = slots.npu().to(sample["slots"].dtype)
        table_cpu = torch.empty((1, N // PAGE), dtype=torch.int32)
        table_cpu[0, :len(self.pages)] = self.pages
        table_cpu[0, len(self.pages):] = int(self.pages[0])
        self.device_table = table_cpu.npu()
        self.active_table = self.device_table[:, :len(self.pages)].contiguous()
        self.lengths = self.device_table.new_tensor([self.context])
        self.offsets = self.device_table.new_tensor([0, Q])
        assert sample["offsets"].tolist() == [0, Q] and sample["scale"] == SCALE
        self.scales = torch.tensor(support.scales[str(self.rank)][
            f"model.layers.{sample['layer']}.self_attn.attn"], dtype=torch.float32, device=self.q.device)
        shape = (POOL, PAGE, KV_HEADS, PAGE)
        self.storage = (self.q.new_zeros(shape), self.q.new_zeros(shape))
        self.native = (self.q.new_zeros(shape), self.q.new_zeros(shape))
        self.shadow_k = resident_key.ResidentKey.from_reserved(self.storage[0])
        self.view = support.view
        self.shadow_v = self.view(self.storage[1], 8)
        self.module = support.module
        self.entries = {}
        self.linked = support.linked
        self.quantizer = support.quantizer
        for begin in range(0, self.context, Q):
            sl = slice(begin, begin + Q)
            resident_key.append(lambda _: None, self.q, self.k[sl], self.v[sl], self.slots[sl],
                                self.shadow_k, self.shadow_v, value_head_scales=self.scales, tokens=16)
        self.q8 = self.quantize_on_device(self.q)


class Support:
    def __init__(self, root):
        from quant_attention import cache

        self.view = cache.view_reserved_kv_page
        self.scales = json.loads(Path("/value-head-scales.json").read_bytes())
        self.module = load_entry(Path("/wide-run/attention_sparse_fallback.py"), "mid_physical")
        self.quantizer = NativeQueryQuantizer(torch.bfloat16, root)
        self.linked = LinkedPrefix(ResidentPoolSource(), BINARY, root)
        assert self.linked.binary_id == BINARY_ID


def native_calls(replay, dtype, mask):
    q, k, v = (x.to(dtype) for x in (replay.q, replay.k, replay.v))
    kp, vp = (torch.empty_like(x, dtype=dtype) for x in replay.native)

    def write(interval):
        torch_npu._npu_reshape_and_cache(key=k[interval], value=v[interval], key_cache=kp, value_cache=vp,
                                        slot_indices=replay.slots[interval])

    for start in range(0, replay.context, Q):
        write(slice(start, start + Q))
    k_pages = kp.flatten(2)
    v_pages = vp.flatten(2)

    def ready():
        return torch_npu.npu_fused_infer_attention_score(
            q, k_pages, v_pages, block_table=replay.active_table, block_size=PAGE, input_layout="TND",
            atten_mask=mask, num_heads=HEADS, num_key_value_heads=KV_HEADS, scale=SCALE,
            actual_seq_lengths=[Q], actual_seq_lengths_kv=[replay.context], sparse_mode=3,
        )[0]

    def update():
        write(slice(replay.offset, replay.context))
        return ready()

    return ready, update


def reference_factory(context):
    path = Path("/attn-source/hybrid_attention.py")
    parsed = ast.parse(path.read_text())
    definitions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and
                   node.name in ("independent_codes", "torch_expected_tile")]
    assert len(definitions) == 2
    names = {"math": math, "torch": torch, "SEQUENCE": context, "COUNT": Q,
             "SCALE": SCALE, "HEADS": HEADS, "KV_HEADS": KV_HEADS, "PAGE": PAGE}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), names)
    return names["independent_codes"], names["torch_expected_tile"]


def reference_result(actual, sample, scales, starts):
    quantize, expected_tile = reference_factory(sample["context"])
    key, key_scale = quantize(sample["key"])
    value, _ = quantize(sample["value"], scales)
    actual = actual.cpu().float()
    assert torch.isfinite(actual).all()
    errors = []
    square, denominator = 0.0, 0.0
    for start in starts:
        expected, fast = expected_tile(sample["query"][start:start+64], key, key_scale, value,
                                       scales, start, upper_log_mass=52.0, packed_pv=True)
        expected = expected.float()
        num = float((actual[start:start+64] - expected).square().sum())
        denom = float(expected.square().sum())
        square += num
        denominator += denom
        errors.append({"start": start, "l2": math.sqrt(num / denom), "fast_heads": fast})
    return {"relative_l2": math.sqrt(square / denominator), "tokens_checked": len(starts)*64,
            "max_tile_l2": max(row["l2"] for row in errors), "tile_checks": errors}


def result_difference(y, saved):
    e = saved.float()
    y = y.cpu().float()
    assert torch.isfinite(y).all()
    return float((y-e).norm()/e.norm())


def prof(graph, path, metric):
    import csv
    api = torch_npu.profiler
    options = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level2,
                                     aic_metrics=getattr(api.AiCMetrics, metric), data_simplification=False)
    with api.profile(activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
                     on_trace_ready=api.tensorboard_trace_handler(str(path)), experimental_config=options) as run:
        for _ in range(3):
            graph()
            torch.npu.synchronize()
            run.step()
    found = sorted(path.rglob("kernel_details.csv"))
    assert len(found) == 1, found
    source = found[0]
    with source.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    times, counters = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for row in rows:
        name = row["Name"]
        times[name].append(float(row["Duration(us)"]))
        for k,v in row.items():
            if k.startswith(("aic_", "aiv_")):
                try:
                    counters[name][k].append(float(v))
                except (ValueError, TypeError):
                    continue
    return {"path": str(source.relative_to(path.parent.parent)), "sha256": digest(source),
            "us": {k: median(v) for k,v in times.items()},
            "counters": {n:{k:median(v) for k,v in fields.items() if any(v)} for n,fields in counters.items()}}


def exercise(root, manifest, support, mask, fixtures):
    path = fixtures / manifest["file"]
    assert path.stat().st_size == manifest["size"] and digest(path) == manifest["sha256"]
    sample = torch.load(path, map_location="cpu", weights_only=True)
    assert all(sample[k] == manifest[k] for k in ("rank", "layer", "context"))
    replay = MidReplay(sample, root, support)
    physical = ResidentValue(replay, replay.slots[-Q:])
    physical.pack(replay.shadow_v)
    outputs = {boundary: torch.empty_like(replay.q) for boundary in ("ready", "update")}
    calls = {}
    for name,dtype in (("cann_bf16", torch.bfloat16), ("cann_fp16", torch.float16)):
        ready, update = native_calls(replay, dtype, mask)
        calls[name+"_ready"] = ready
        calls[name+"_update"] = update
    calls["tle_ready"] = partial(physical.run, "ready", outputs["ready"], "packed_pv")
    calls["tle_update"] = partial(physical.run, "operator_update", outputs["update"], "packed_pv")
    stock_error = result_difference(calls["cann_bf16_ready"](), sample["output"])
    assert stock_error < 0.005, stock_error
    graphs = {key: capture(call) for key,call in calls.items()}
    for name in ("tle_update", "tle_ready"):
        graphs[name]()
    torch.npu.synchronize()
    scales = replay.scales.cpu()
    starts = range(0, Q, 64) if sample["rank"] == 0 and sample["layer"] == 2 else TILES
    correctness = reference_result(outputs["update"], sample, scales, starts)
    initial = outputs["update"].clone()
    assert torch.equal(initial, outputs["ready"])
    replay.device_table[0, replay.context // PAGE:].fill_(int(replay.pages[-1]))
    graphs["tle_update"]()
    torch.npu.synchronize()
    assert torch.equal(outputs["update"], initial), "right padding affected a visible output"
    replay.device_table[0, replay.context // PAGE:].fill_(int(replay.pages[0]))
    stress = None
    if sample["rank"] == 0 and sample["layer"] == 2:
        changed = sample["query"].clone()
        changed[8128:, :2] *= 4
        replay.q.copy_(changed)
        graphs["tle_update"]()
        torch.npu.synchronize()
        stress = reference_result(outputs["update"], dict(sample, query=changed), scales, (8128,))
        replay.q.copy_(sample["query"])
        graphs["tle_update"]()
        torch.npu.synchronize()
        assert torch.equal(outputs["update"], initial)
    assert correctness["relative_l2"] < 0.01 and correctness["max_tile_l2"] < 0.01, correctness
    assert stress is None or stress["relative_l2"] < 0.01, stress
    timings = graph_samples(graphs, ROUNDS)
    medians = {key: median(value) for key,value in timings.items()}
    ratios = {dtype: {section: medians["tle_"+section]/medians["cann_"+dtype+"_"+section]
                     for section in ("ready","update")} for dtype in ("fp16","bf16")}
    result = dict(fixture=manifest, baseline_matches_capture_l2=stock_error,
                  independent=correctness, stress=stress, padding_bitwise=True,
                  samples_ms=timings, medians_ms=medians, ratios=ratios, profiles={})
    print("FLAGOS_MID_GATE", sample["rank"], sample["layer"], sample["context"],
          correctness["relative_l2"], correctness["tokens_checked"], medians, ratios, flush=True)
    if sample["rank"] == 0 and sample["layer"] == 2:
        profiling = root / f"kv{sample['context']}"
        for arm in ("cann_bf16_ready","tle_ready","tle_update"):
            for metric in ("PipeUtilization","MemoryAccess"):
                label = arm + "-" + metric
                result["profiles"][label] = prof(graphs[arm], profiling / label, metric)
    return result


@torch.inference_mode()
def main(output, fixtures):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(8)
    assert digest(BINARY) == BINARY_ID
    frozen = json.loads((fixtures.parent / "optimized.json").read_bytes())
    assert frozen["completed"] and frozen["physical_devices"] == [2,3]
    assert {(x["rank"],x["layer"],x["context"]) for x in frozen["fixtures"]} == {
        (r,l,c) for r in (0,1) for l in (2,47) for c in CONTEXTS
    }
    work = output.parent / "mid_link"
    work.mkdir()
    support = Support(work)
    mask = torch.ones((2048, 2048), device="npu", dtype=torch.bool).triu_(1)
    result = {"completed":False, "binary_sha256":BINARY_ID, "rounds":ROUNDS, "cases":[]}
    for row in sorted(frozen["fixtures"],key=lambda j:(j["context"],j["layer"],j["rank"])):
        result["cases"].append(exercise(output.parent, row, support, mask, fixtures))
        output.write_text(json.dumps(result, indent=2) + "\n")
        gc.collect()
        torch.npu.empty_cache()
    result["completed"] = True
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.fixtures)
