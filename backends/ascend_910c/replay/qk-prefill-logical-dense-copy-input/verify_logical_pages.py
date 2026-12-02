"""Check compact logical paging on a pool larger than the frozen kernel grid."""
import argparse
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch_npu

import prepare_epilogue_ref as original
import prepare_logical_pages as remapped
import prepare_dense_logical_pages as dense
from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention.cache import view_reserved_kv_page
from verify_headwise import FIXTURE_SHA, capture
from verify_prefix import setup


PAGES = 768
SHIFT = 257
LOGICAL_PAGES = 256
PAGE_SIZE = 128


def expected(key, value, table, value_scales):
    physical = table[0].long()
    mask = (physical >= 0) & (physical < PAGES)
    safe = torch.where(mask, physical, 0)
    k = key.codes.index_select(0, safe).transpose(1, 2).contiguous()
    k = torch.where(mask[:, None, None, None], k, 0)
    ks = key.scales.index_select(0, safe).transpose(1, 2).contiguous()
    ks = torch.where(mask[:, None, None], ks, 1.0)
    words = (ks.reshape(-1) / 64.0).view(torch.int32).bitwise_and(-8192)
    encoded = torch.stack((words, torch.zeros_like(words)), dim=-1).flatten()
    v = value.codes.index_select(0, safe).permute(2, 0, 1, 3).contiguous()
    v = torch.where(mask[None, :, None, None], v, 0).view(1, 2, 128, 256, 128)
    logical = torch.arange(LOGICAL_PAGES, dtype=torch.int32, device=table.device)
    mapped_table = torch.where(mask, logical, -1)
    ids = torch.where(mask, logical, 0)
    plan = torch.empty(131, dtype=torch.int32, device=table.device)
    plan[:128] = (ids[::2] | (ids[1::2] << 8) | (mask[::2].int() << 16) | (mask[1::2].int() << 17))
    plan[128:130] = value_scales.view(torch.int32)
    plan[130] = torch.where(mask, logical, LOGICAL_PAGES).min()
    return (k, ks, encoded, v.half(), v.bfloat16(), plan, mapped_table.view(1, -1))


def run_dtype(args, report, dtype):
    _, (table, _, _, _), scales, _, storage, (_, key, value) = setup(args.fixture, dtype)
    assert table.shape == (1, LOGICAL_PAGES)
    device = table.device
    extended = torch.empty((2, PAGES, *storage.shape[2:]), dtype=dtype, device=device)
    extended[:, SHIFT:SHIFT + LOGICAL_PAGES].copy_(storage)
    k_large, v_large = (view_reserved_kv_page(base, 8) for base in extended)
    moved = table + SHIFT
    variants = {"logical_masked": remapped, "logical_dense": dense}
    mapped_table = {name: torch.empty_like(table) for name in variants}
    out = {name: module.buffers(k_large, moved) for name, module in variants.items()}
    plan = {name: torch.full((136,), -7, dtype=torch.int32, device=device) for name in variants}
    base_out = original.buffers(key, table)
    base_plan = torch.empty((136,), dtype=torch.int32, device=device)
    calls = {"physical_256": partial(original.run, key, value, table, base_out, PAGE_SIZE, base_plan, scales)}
    for name, module in variants.items():
        calls[name] = partial(module.run, k_large, v_large, moved, out[name], PAGE_SIZE,
                              plan[name], scales, mapped_table[name])
    graphs = {arm: capture(fn) for arm, fn in calls.items()}
    stage = {"checks": {}}
    report["trials"][str(dtype)] = stage

    def check(name):
        for arm in variants:
            graphs[arm]()
        torch.npu.synchronize()
        reference = expected(k_large, v_large, moved, scales)
        evidence = {}
        for arm in variants:
            buffers = (*out[arm], plan[arm][:131], mapped_table[arm])
            for field, result, expected_out in zip(("K", "K_scale", "FixPipe", "V_fp16", "V_bf16",
                                                     "descriptors", "page_table"), buffers, reference):
                assert torch.equal(result, expected_out), (name, arm, field, int((result != expected_out).sum()))
            assert (plan[arm][131:] == -7).all()
            evidence[arm] = {"exact": True, "elements": sum(b.numel() for b in buffers)}
        stage["checks"][name] = evidence
        publish(args.output, report, "logical_page_prepare_checked", {"dtype": str(dtype), "case": name})

    frozen = moved.clone()
    check("physical_ids_above_255")
    moved[0, 7:10].copy_(frozen[0, 7:10].flip(0))
    moved[0, 9].copy_(moved[0, 7])
    check("permuted_and_aliasing_pages")
    moved[0, 7] = -1
    moved[0, 9] = PAGES
    check("unmapped_and_out_of_range_pages")
    moved.fill_(-1)
    check("all_pages_missing")
    moved.copy_(frozen)
    check("restored_same_graph")
    stage["samples_ms"] = timed_arms(graphs, rounds=24)
    stage["median_ms"] = {arm: median(xs) for arm, xs in stage["samples_ms"].items()}
    stage["completed"] = True
    publish(args.output, report, "logical_page_prepare_completed", {"dtype": str(dtype), "median_ms": stage["median_ms"]})


@torch.inference_mode()
def main(args):
    args.output.mkdir()
    torch.npu.set_device(0)
    assert digest(args.fixture) == FIXTURE_SHA
    report = {"fixture_sha256": FIXTURE_SHA, "device": torch.npu.get_device_name(),
              "logical_pages": LOGICAL_PAGES, "physical_pool": PAGES,
              "source_sha256": {name: digest(Path(m.__file__)) for name, m in
                                zip(("physical", "logical_masked", "logical_dense"), (original, remapped, dense))},
              "trials": {}}
    for dtype in (torch.float16, torch.bfloat16):
        run_dtype(args, report, dtype)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    main(parser.parse_args())
