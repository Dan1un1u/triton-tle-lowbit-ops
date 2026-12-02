"""Test tiled KV writes against the current row kernels on a fixed fixture."""

import argparse
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch_npu

from kv_tile import write_rows
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import cache
from verify_headwise import FIXTURE_SHA, KEYS, QUERY, capture
from verify_prefix import setup


def reference(source, scales):
    values = source.cpu().float()
    if scales is None:
        maximum = values.abs().amax(dim=-1)
        scales = torch.where(maximum > 0, maximum / 127, 1.0)
    else:
        scales = scales.cpu()[None, :].expand(values.shape[:-1])
    return (values / scales[..., None]).round().clamp(-127, 127).to(torch.int8), scales


def compare(cache_view, source, slots, scales):
    page_size = cache_view.codes.shape[1]
    slots = slots.cpu()
    valid = (slots >= 0) & (slots < cache_view.codes.shape[0] * page_size)
    physical = slots[valid]
    expected_codes, expected_scales = reference(source, scales)
    code = cache_view.codes.cpu()[physical // page_size, physical % page_size]
    scale = cache_view.scales.cpu()[physical // page_size, physical % page_size]
    model = expected_codes[valid].float() * expected_scales[valid][..., None]
    values = code.float() * scale[..., None]
    relative_l2 = ((values - model).norm() / model.norm()).item()
    assert relative_l2 < 0.01
    return {
        "relative_l2": relative_l2,
        "written": int(valid.sum()),
        "codes_exact": torch.equal(code, expected_codes[valid]),
        "scales_exact": torch.equal(scale, expected_scales[valid]),
    }


def run(fixture, dtype, output, report, tiles):
    (_, keys, values), (_, _, _, slots), scales, _, storage, _ = setup(fixture, dtype)
    begin = KEYS - QUERY
    k, v, slots = keys[begin:].clone(), values[begin:].clone(), slots[begin:].clone()
    assert slots.unique().numel() == QUERY
    complete = storage.clone()
    trials, graphs, calls = {}, {}, {}
    report["dtype"][str(dtype)] = trials
    for name, tile in [("rows", None), *[(f"tile{n}", n) for n in tiles]]:
        resident = complete.clone()
        kc, vc = (cache.view_reserved_kv_page(tensor, 8) for tensor in resident)

        def host_arm(kc, vc, tile):
            if tile is None:
                cache.write_paged_kv(k, v, slots, kc, vc, value_head_scales=scales)
            else:
                write_rows(k, kc, slots, None, tile=tile)
                write_rows(v, vc, slots, scales, tile=tile)

        call = partial(host_arm, kc, vc, tile)
        try:
            graph = capture(call)
            graph()
            torch.npu.synchronize()
        except Exception as error:
            if tile is None:
                raise
            trials[name] = {"failure": str(error).splitlines()[-1][:450]}
            publish(output, report, "tiled_kv_compile_failure", {"dtype": str(dtype), "arm": name})
            continue
        trials[name] = {
            "k": compare(kc, k, slots, None),
            "v": compare(vc, v, slots, scales),
        }
        calls[name] = (resident, graph)
        graphs[name] = graph

    base = calls["rows"][0].view(torch.uint8)
    for name, (resident, _) in calls.items():
        assert torch.equal(base, resident.view(torch.uint8)), (dtype, name, "nominal")
        trials[name]["native_bytes_exact"] = True
    samples = timed_arms(graphs, rounds=16)
    for name, series in samples.items():
        trials[name]["samples_ms"] = series
        trials[name]["median_ms"] = median(series)

    # The same graph must respect remapped and invalid slots at replay.
    k[0].zero_()
    v[1].zero_()
    slots.copy_(slots.roll(19))
    slots[:2] = -1
    slots[2] = storage.shape[1] * storage.shape[2]
    for scenario in ("remapped", "scrambled"):
        if scenario == "scrambled":
            slots.copy_(slots.reshape(-1, 2).flip(1).reshape(-1))
        for resident, graph in calls.values():
            resident.copy_(complete)
            graph()
        torch.npu.synchronize()
        for name, (resident, _) in calls.items():
            assert torch.equal(base, resident.view(torch.uint8)), (dtype, name, scenario)
            trials[name]["replayed_" + scenario + "_slots_exact"] = True
    publish(output, report, "tiled_kv_latency", {
        "dtype": str(dtype),
        "medians": {name: arm.get("median_ms") for name, arm in trials.items()},
    })


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    report = {
        "fixture_sha256": FIXTURE_SHA,
        "kernel_sha256": digest(Path(__file__).with_name("kv_tile.py")),
        "device": torch.npu.get_device_name(),
        "dtype": {},
    }
    for dtype in (torch.float16, torch.bfloat16):
        run(args.fixture, dtype, args.output, report, (8, 16, 32))
    assert any(key.startswith("tile") and "median_ms" in arm
               for row in report["dtype"].values() for key, arm in row.items())
    publish(args.output, report, "tiled_kv_done", {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(parser.parse_args())
