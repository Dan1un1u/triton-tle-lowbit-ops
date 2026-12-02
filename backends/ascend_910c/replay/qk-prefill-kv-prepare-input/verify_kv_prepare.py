"""Verify full page preparation under replay and measure its device cost."""
import argparse
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch_npu

from pack_prefix_scale import pack_fixpipe_words
from prepare_kv import buffers, run
from profile_av_qdq import publish
from profile_p_pack import timed_arms
from run_vendor_full import profile
from verify_headwise import FIXTURE_SHA, capture
from verify_prefix import setup


FIELDS = ("key", "key_scale", "fixpipe_words", "value_fp16", "value_bf16")


def trial(output, report, fixture, dtype):
    _, (table, _, _, _), _, _, _, (_, key, value) = setup(fixture, dtype)
    pages, _, heads, _ = key.codes.shape
    logical = table.shape[1]
    prepared = {}
    batches = {"tile64": buffers(key, table), "tile128": buffers(key, table)}

    def current():
        codes = key.codes.transpose(1, 2).contiguous()
        scale = key.scales.transpose(1, 2).contiguous()
        ids = torch.where((table >= 0) & (table < pages), table, 0)
        v = value.codes.index_select(0, ids.reshape(-1))
        v = v.view(1, logical // 2, 2, 128, heads, 128).permute(0, 4, 1, 2, 3, 5).contiguous()
        v = v.view(1, heads, logical // 2, 256, 128)
        prepared["current"] = (codes, scale, pack_fixpipe_words(scale).view(torch.int32), v.half(), v.bfloat16())

    calls = {"current": current, **{name: partial(run, key, value, table, items, tile)
                                   for (name, items), tile in zip(batches.items(), (64, 128))}}
    graphs = {}
    for name, call in calls.items():
        print("FLAGOS_KV_PREPARE_CAPTURE", str(dtype), name, flush=True)
        graphs[name] = capture(call)

    state = {"checks": {}, "profiles": {},
             "key_strides": list(key.codes.stride()), "scale_strides": list(key.scales.stride()),
             "value_strides": list(value.codes.stride())}
    report["trials"][str(dtype)] = state

    def check(label):
        for graph in graphs.values():
            graph()
        torch.npu.synchronize()
        matches = {}
        for arm, items in batches.items():
            for field, dst, ref in zip(FIELDS, items, prepared["current"]):
                assert torch.equal(dst, ref), (label, arm, field, int((dst != ref).sum()))
            matches[arm] = {field: out.numel() for field, out in zip(FIELDS, items)}
        state["checks"][label] = matches

    check("frozen")
    original = table[0, 7:11].clone()
    assert len(original.unique()) == 4
    table[0, 7:11].copy_(original.flip(0))
    check("swapped_pages")
    table[0, 8], table[0, 9] = -1, pages
    check("missing_and_out_of_range_pages")
    table[0, 7:11].copy_(original)
    check("restored_page_table")
    position = (0, slice(0, 16), slice(None))
    old_scale = key.scales[position].clone()
    old_k = key.codes[position].clone()
    old_v = value.codes[position].clone()
    key.scales[position].copy_(old_scale * 2)
    key.codes[position].copy_(-old_k)
    value.codes[position].copy_(-old_v)
    check("rewritten_cache_payload")
    key.scales[position].copy_(old_scale)
    key.codes[position].copy_(old_k)
    value.codes[position].copy_(old_v)
    check("restored_same_graph")

    state["samples_ms"] = timed_arms(graphs, rounds=16)
    state["median_ms"] = {name: median(samples) for name, samples in state["samples_ms"].items()}
    if dtype == torch.float16:
        for name, call in calls.items():
            state["profiles"][name] = profile(output / name, call, "PipeUtilization")
    state["completed"] = True
    publish(output, report, "kv_prepare_completed", {"dtype": str(dtype), "median_ms": state["median_ms"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    args = cli.parse_args()
    args.output.mkdir()
    torch.npu.set_device(0)
    report = {"device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA, "trials": {}}
    with torch.inference_mode():
        for dtype in (torch.float16, torch.bfloat16):
            trial(args.output, report, args.fixture, dtype)
