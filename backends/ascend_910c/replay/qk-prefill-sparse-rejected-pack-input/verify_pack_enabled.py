"""Verify grouped packing for empty and active fallback groups on the same graph."""
import argparse
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu

from pack_enabled import pack_enabled_groups
from pack_rejected import pack_rejected_bits
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from verify_headwise import FIXTURE_SHA, QUERY, capture
from verify_prefix import setup


BASE = Path("/compact-ref/attention_compact_fallback.py")
BASE_SHA = "48ac51aa11dc961e14d3cb2d9b60d2f3c803b4cca69ab43a2ea2c3f54cd0c4fc"
TILES, SPAN, HEADS = 128, 32, 16
GROUPS = HEADS // 2
TASKS = TILES * GROUPS
WORKERS = TASKS // SPAN
CASES = {
    "no_rejections": [],
    "two_workers": [0, 4 * TILES + 1],
    "one_worker_twice": [0, 1],
    "one_worker_with_25": list(range(25)),
    "last_partial_query": [TASKS - 1],
    "restored_same_graph": [],
}


def factory():
    assert digest(BASE) == BASE_SHA
    spec = spec_from_file_location("quant_attention._compact_ref", BASE)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.pack_rejected_q


def run_dtype(out, report, fixture, dtype):
    _, (_, _, offsets, _), _, _, _, (q, _, _) = setup(fixture, dtype)
    device = q.codes.device
    needed = torch.zeros((TASKS,), dtype=torch.int32, device=device)
    enabled = torch.zeros((WORKERS,), dtype=torch.int32, device=device)
    masks = torch.zeros_like(enabled)
    buffers = {arm: (torch.empty((TASKS, 128, 128), dtype=torch.int8, device=device),
                     torch.empty((TASKS, 128), dtype=torch.float32, device=device))
               for arm in ("per_tile", "group_enabled", "bitmask")}
    options = dict(num_warps=4, multibuffer=False)
    call = {
        "per_tile": partial(factory()[(TILES, GROUPS, 1)], needed, q.codes, q.scales, offsets,
                            *buffers["per_tile"], TILES, QUERY, QUERY, HEADS, **options),
        "group_enabled": partial(pack_enabled_groups[(WORKERS, 2, 1)], enabled, q.codes, q.scales, offsets,
                                 *buffers["group_enabled"], SPAN, TILES, QUERY, QUERY, HEADS, **options),
        "bitmask": partial(pack_rejected_bits[(WORKERS, 2, 1)], masks, q.codes, q.scales, offsets,
                           *buffers["bitmask"], SPAN, TILES, QUERY, QUERY, HEADS, **options),
    }
    graphs = {arm: capture(fn) for arm, fn in call.items()}
    stage = {"checks": {}, "timing": {}}
    report["trials"][str(dtype)] = stage

    def set_case(tasks, count):
        needed.zero_()
        if tasks:
            indices = torch.tensor(tasks, dtype=torch.int64, device=device)
            needed.index_fill_(0, indices, 1)
        enabled.copy_(needed.reshape(WORKERS, SPAN).amax(dim=1))
        bitmap = [0] * WORKERS
        for task in tasks:
            worker, bit = divmod(task, SPAN)
            bitmap[worker] |= 1 << bit
        signed = [word if word < 1 << 31 else word - (1 << 32) for word in bitmap]
        masks.copy_(torch.tensor(signed, dtype=torch.int32).to(device))
        offsets[1] = count

    for name, tasks in CASES.items():
        count = QUERY - 37 if name == "last_partial_query" else QUERY
        set_case(tasks, count)
        code_ref = q.codes.reshape(TILES, 64, GROUPS, 2, 128).permute(2, 0, 1, 3, 4)
        scale_ref = q.scales.reshape(TILES, 64, GROUPS, 2).permute(2, 0, 1, 3)
        live = torch.arange(QUERY, dtype=torch.int32, device=device).reshape(1, TILES, 64, 1) < count
        code_ref = torch.where(live[..., None], code_ref, 0).reshape(TASKS, 128, 128)
        scale_ref = torch.where(live, scale_ref, 0.0).reshape(TASKS, 128)
        for arm, (codes, scales) in buffers.items():
            codes.fill_(-128)
            scales.fill_(-1.0)
            graphs[arm]()
        torch.npu.synchronize()

        for arm, (codes, scales) in buffers.items():
            if arm == "group_enabled":
                wanted = enabled[:, None].expand(-1, SPAN).reshape(TASKS).bool()
            else:
                wanted = needed.bool()
            assert torch.equal(codes, torch.where(wanted[:, None, None], code_ref, -128)), (name, arm, "codes")
            assert torch.equal(scales, torch.where(wanted[:, None], scale_ref, -1.0)), (name, arm, "scales")
        stage["checks"][name] = {"rejections": len(tasks), "live_q": count, "exact": True}
        publish(out, report, "fallback_pack_checked", {"dtype": str(dtype), "case": name})

    for name in ("no_rejections", "two_workers", "one_worker_with_25"):
        set_case(CASES[name], QUERY)
        samples = timed_arms(graphs, rounds=24)
        stage["timing"][name] = {"samples_ms": samples,
                                 "median_ms": {arm: median(times) for arm, times in samples.items()}}
    stage["completed"] = True
    publish(out, report, "fallback_pack_completed",
            {"dtype": str(dtype), "timing": {k: x["median_ms"] for k, x in stage["timing"].items()}})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    assert digest(args.fixture) == FIXTURE_SHA
    report = {"fixture_sha256": FIXTURE_SHA, "reference_sha256": BASE_SHA,
              "source_sha256": digest(Path(__file__).with_name("pack_rejected.py")), "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run_dtype(args.output, report, args.fixture, dtype)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(parser.parse_args())
