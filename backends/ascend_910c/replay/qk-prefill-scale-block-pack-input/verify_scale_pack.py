"""Check and time batch Q scale packing against an independent CPU reference."""
import argparse
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch_npu

from pack_scales_by_block import BlockScaleLaunch
from profile_av_qdq import publish
from profile_p_pack import timed_arms
from query_direct_support import pack_query_scales
from run_vendor_full import profile
from verify_headwise import FIXTURE_SHA, QUERY, capture
from verify_prefix import setup


def expected_pack(scales, first, last):
    tokens, heads = scales.shape
    pad = torch.zeros_like(scales)
    if 0 <= first < last <= tokens:
        pad[:last - first].copy_(scales[first:last])
    return pad.view(tokens // 64, 64, heads // 2, 2).permute(2, 0, 1, 3).reshape(-1, 128)


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    _, (_, _, offsets, _), _, _, _, (query, _, _) = setup(args.fixture, torch.float16)
    tokens, heads, _ = query.codes.shape
    assert tokens == QUERY and heads == 16 and offsets.tolist() == [0, tokens]
    scales = query.scales.view(tokens, heads)
    reference = scales.cpu()
    tiles, groups = tokens // 64, heads // 2
    packers = {"control": pack_query_scales, "blocked": BlockScaleLaunch()}
    outs = {name: torch.empty((tiles * groups, 128), dtype=scales.dtype, device=scales.device) for name in packers}
    options = dict(num_warps=4, multibuffer=False)

    def run(arm):
        packers[arm][(tiles, groups)](scales, offsets, outs[arm], tiles, tokens, tokens, heads, **options)

    calls = {arm: partial(run, arm) for arm in packers}
    graphs = {arm: capture(call) for arm, call in calls.items()}
    report = {"fixture_sha256": FIXTURE_SHA, "device": torch.npu.get_device_name(), "checks": {}, "profiles": {}}
    for label, first, last in (("nominal", 0, tokens), ("offset_and_tail", 23, tokens - 7),
                               ("only_tail", tokens - 11, tokens), ("invalid", -1, tokens), ("restored", 0, tokens)):
        offsets.copy_(torch.tensor([first, last], dtype=offsets.dtype, device=offsets.device))
        for graph in graphs.values():
            graph()
        torch.npu.synchronize()
        expected = expected_pack(reference, first, last)
        for arm, out in outs.items():
            assert torch.equal(out.cpu(), expected), (label, arm)
        report["checks"][label] = expected.numel()
    report["samples_ms"] = timed_arms(graphs, rounds=16)
    report["median_ms"] = {arm: median(samples) for arm, samples in report["samples_ms"].items()}
    publish(args.output, report, "scale_pack_latency", report["median_ms"])
    for arm, call in calls.items():
        report["profiles"][arm] = profile(args.output / arm, call, "PipeUtilization")
    report["completed"] = True
    publish(args.output, report, "scale_pack_done", list(report["profiles"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(cli.parse_args())
