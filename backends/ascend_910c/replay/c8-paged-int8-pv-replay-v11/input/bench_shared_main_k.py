"""Replay the retained 8K/32K Attention schedule with a direct C8 K reader."""

from functools import partial
from hashlib import sha256
import inspect
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from replay_fallback import (
    HEADS, KV_HEADS, N, PAGE, POOL, Q, LinkedPrefix, Replay, ResidentPoolSource, cache,
    capture, graph_samples, physical_rows, quantize,
)
from replay_guard import error, reference_attention
from resident_value import ResidentValue
from test_writeback import cann_calls


PINS = (
    "3a5b851a19be067af571a50c0fc7eae3ba33cb54590a033bbc64c0c37e9f1cee",
    "c8176ace23abed1a751e6c26f647652a5430ad3e7a2fa9e4c8603613c6840ae4",
)
STEPS = {"f16": 64, "s8": 1024}
C8_PAGE = 512
MODES = ("f16", "s8")


def pytorch_reference(mode):
    source = inspect.getsource(reference_attention)
    updates = {
        "math.exp(40.0)": "math.exp(52.0)",
        "fast_output = pv.sum(1) *": "fast_output = pv.sum(1).bfloat16().float() *",
    }
    if mode == "s8":
        updates.update({
            "truncated_scale = (ks / 64)": "truncated_scale = (ks / 1024)",
            "scores = (raw_scores * truncated_scale[:, None, :extent]).half()":
                "scores = (raw_scores * truncated_scale[:, None, :extent]).round().clamp(-128, 127).half()",
            "scores = scores * (q_scale * 64).half()": "scores = scores * (q_scale * 1024).half()",
        })
    for old, new in updates.items():
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    scope = {}
    exec(compile(source, "<torch-c8-per-channel-qk>", "exec"), reference_attention.__globals__, scope)
    return scope["reference"]


def codes_and_scales(replay):
    keys = replay.k.cpu().float()
    channel_max = keys.abs().amax(dim=0)
    channel_scale = (channel_max / 127.0).bfloat16().float()
    channel_scale = torch.where(channel_scale != 0, channel_scale, 1.0)
    key_codes = (keys / channel_scale).round().clamp(-127, 127).to(torch.int8)
    kv_for_q = torch.arange(HEADS) // (HEADS // KV_HEADS)
    folded_query = replay.q.cpu().float() * channel_scale[kv_for_q][None, :, :]
    query_code, query_scale = quantize(folded_query)
    return key_codes, query_code, query_scale


class Launch:
    def __init__(self, link, key, scales, words):
        self.link, self.key, self.scales, self.words = link, key, scales, words

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            assert grid == (128, 8, 1) and args[1].dtype == torch.int8 and args[4].dtype == torch.float32
            self.link[grid](*args[:1], self.key, args[2], self.scales, self.words, *args[5:], **kwargs)
        return run


def replay_rank(rank, output, binaries, report):
    replay = Replay(Path("/real-fixtures"), rank, output.parent)
    assert replay.sha == PINS[rank] and replay.offset == N - Q
    key_codes, query_codes, scales = codes_and_scales(replay)
    replay.q8 = cache.QuantizedRows(query_codes.npu(), scales.npu(), PAGE, 8)
    shared_key = key_codes.view(N // C8_PAGE, C8_PAGE, KV_HEADS, PAGE // 32, 32)
    shared_key = shared_key.permute(0, 2, 3, 1, 4).contiguous().npu()
    nd = key_codes.view(N // PAGE, PAGE, KV_HEADS, PAGE).transpose(1, 2).contiguous()
    replay.shadow_k.packed_codes.index_copy_(0, replay.pages.npu(), nd.npu())
    replay.shadow_k.packed_scales.fill_(1.0)

    layout = ResidentValue(replay, replay.slots[-Q:])
    layout.pack(replay.shadow_v)
    layout.verify()
    workspace = output.parent / f"shared-c8-rank{rank}"
    workspace.mkdir()
    result = dict(fixture_sha256=replay.sha, accuracy={}, paired={}, ready_medians_ms={})
    report["ranks"][str(rank)] = result

    def write():
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    vendor, _ = cann_calls(replay)
    graphs = {"cann_fp16": capture(vendor)}
    live_arguments = {}
    torch.npu.synchronize()
    vc, vs = quantize(replay.v, replay.scales)
    reference_v = physical_rows(vc, vs, replay.pages)
    reference_k = physical_rows(key_codes, torch.ones((N, KV_HEADS)), replay.pages)
    for mode in MODES:
        step = STEPS[mode]
        factor_bits = torch.tensor([1.0 / step], dtype=torch.float32).view(torch.int32).item()
        word = factor_bits | (1 << 46)
        existing = replay.shadow_k.words
        entire = torch.full_like(existing.view(torch.int64), word).view(torch.float32).view_as(existing)
        constants = torch.full((128,), word, dtype=torch.int64, device="npu").view(torch.float32)
        query_scales = replay.q8.scales
        if mode == "s8":
            query_scales = query_scales * (step / 128)
        outputs = {}
        layouts = [
            ("previous_layout", replay.shadow_k.packed_codes, entire),
            ("direct_nz", shared_key, constants),
        ]
        if mode + "_scalar_nz" in binaries:
            layouts.append(("scalar_nz", shared_key, constants))
        for route, codes, words in layouts:
            name = mode + "_" + route
            directory = workspace / name
            directory.mkdir()
            prefix = LinkedPrefix(ResidentPoolSource(), binaries[name], directory)
            launch = Launch(prefix, codes, query_scales, words)
            target = torch.empty_like(replay.q)
            outputs[route] = target
            # ACLGraph stores device addresses. Keep scale words and result buffers
            # alive across captures and across the entire interleaved timing loop.
            live_arguments[name] = (launch, target)

            def call(launch, target):
                replay.linked = launch
                return layout.run("ready", target, "packed_pv")

            graphs[name] = capture(partial(call, launch, target))
        for route in outputs:
            graphs[mode + "_" + route]()
        torch.npu.synchronize()
        identical = torch.equal(outputs["previous_layout"], outputs["direct_nz"])
        layout_comparison = error(outputs["direct_nz"], outputs["previous_layout"])
        print("FLAGOS_SHARED_MAIN_LAYOUT", rank, mode, identical, layout_comparison, flush=True)
        assert identical, (rank, mode, layout_comparison)
        scalar_bitwise = None
        if "scalar_nz" in outputs:
            scalar_bitwise = torch.equal(outputs["direct_nz"], outputs["scalar_nz"])
            result.setdefault("scalar", {})[mode] = dict(
                bitwise=scalar_bitwise, **error(outputs["scalar_nz"], outputs["direct_nz"])
            )
            if not scalar_bitwise:
                del graphs[mode + "_scalar_nz"]
        expected, flags = pytorch_reference(mode)(
            replay.q8, reference_k, reference_v, replay.device_table, replay.scales, N, replay.q.dtype,
        )
        checks = error(outputs["direct_nz"], expected)
        result["accuracy"][mode] = dict(checks, bitwise=identical, rejected=int((~flags.bool().all(dim=1)).sum()))
        if scalar_bitwise:
            result["scalar"][mode]["same_precision_l2"] = error(outputs["scalar_nz"], expected)["complete"]
        print("FLAGOS_SHARED_MAIN_REFERENCE", rank, mode, result["accuracy"][mode], flush=True)
        write()
        assert checks["complete"] < .01 and checks["finite"], (rank, mode, checks)

    samples = graph_samples(graphs, 24)
    result["ready_medians_ms"] = {name: median(values) for name, values in samples.items()}
    result["samples_ms"] = samples
    for mode in MODES:
        _, reference_output = live_arguments[mode + "_previous_layout"]
        for route in ("direct_nz", "scalar_nz"):
            name = mode + "_" + route
            if name in samples:
                _, actual = live_arguments[name]
                assert torch.equal(actual, reference_output), (rank, name, "after mixed replay")
        a, b = (samples[mode + "_" + route] for route in ("previous_layout", "direct_nz"))
        result["paired"][mode] = dict(
            saving_ms=median(x - y for x, y in zip(a, b, strict=True)),
            wins=sum(x > y for x, y in zip(a, b, strict=True)),
        )
        if mode + "_scalar_nz" in samples:
            candidate = samples[mode + "_scalar_nz"]
            result["scalar"][mode]["paired_saving_ms"] = median(
                x - y for x, y in zip(b, candidate, strict=True)
            )
            result["scalar"][mode]["faster_pairs"] = sum(x > y for x, y in zip(b, candidate, strict=True))
        if mode in result.get("scalar", {}):
            print("FLAGOS_SHARED_SCALAR", rank, mode, result["scalar"][mode], flush=True)
    print("FLAGOS_SHARED_MAIN_TIMING", rank, result["ready_medians_ms"], result["paired"], flush=True)
    write()


@torch.inference_mode()
def main(output):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(2)
    binaries = {
        "f16_previous_layout": Path("/padded/probability_nz.o"),
        "s8_previous_layout": Path("/events/probability_nz.o"),
        "f16_direct_nz": Path("/shared-main/shared-f16.o"),
        "s8_direct_nz": Path("/shared-main/shared-s8.o"),
    }
    scalar = Path("/shared-scalar")
    if scalar.is_dir():
        for mode in MODES:
            binaries[mode + "_scalar_nz"] = scalar / f"shared-{mode}.o"
    report = dict(completed=False, shape=[Q, N, 64, PAGE], steps=STEPS,
                  boundary="prepared mixed Q/K/V to output, with the retained BF16 PV",
                  binaries={name: sha256(p.read_bytes()).hexdigest() for name, p in binaries.items()},
                  ranks={})
    for rank in range(2):
        replay_rank(rank, output, binaries, report)
    report["completed"] = True
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))
