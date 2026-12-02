"""Validate UB layout changes for the 910C prefix without changing arithmetic."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch_npu

from diagnose_prefix import loaded
from quant_attention import attention_ascend_carried as carried
from quant_attention.reference import relative_l2
from profile_p_pack import timed_arms
from run_vendor_full import profile
from verify_headwise import capture
from statistics import median

from trace_carried import HEADS, KEYS, KV_HEADS, PAGE, QUERY, ROWS, SCALE


ROOT = Path("/result")
BINARIES = {"control": Path("/current/prefix-flex.o"), "right": ROOT / "right.o", "convert": ROOT / "convert.o"}
BASELINE_SHA = "162dac64b2e1b484e1a4d2a3ade6746a58b73ce3530e0b325c595d0b807456f1"
FACTORY_SHA = "22909e660e5c46f658a5cd680e23877964123ada1d5caff0526ee001a2f8dee2"


def reference(data, table, context):
    pair_size = 2 * PAGE
    pairs = (context + ROWS // 2 + pair_size - 1) // pair_size
    assert pairs >= 2 and pairs % 2 == 0
    elements = pairs * pair_size
    page_ids = table[0, :2 * pairs].long()
    available = (page_ids >= 0) & (page_ids < data["k"].shape[0])
    physical = torch.where(available, page_ids, 0)
    keys = data["k"][physical, 0].float().reshape(elements, PAGE)
    fixed = (data["ks"][physical, 0].flatten().contiguous() / 64).view(torch.int32).bitwise_and(-8192).view(torch.float32)
    score = ((data["q"].float() @ keys.T) * fixed[None, :]).half()
    logits = (score * (data["qs"] * (SCALE * 64)).half()[:, None]).float()
    visible = available.repeat_interleave(PAGE)[None, :] & (
        torch.arange(elements)[None, :] <= (torch.arange(ROWS)[:, None] // 2 + context)
    )
    weights = logits.masked_fill(~visible, -torch.inf).exp().reshape(ROWS, pairs, 2, PAGE)
    pairwise = weights.sum(dim=2).sum(dim=-1).sum(dim=-1)
    p = weights.bfloat16().float().reshape(ROWS, pairs, pair_size)
    numerator = (p.transpose(0, 1) @ data["v"][0, 0, :pairs].float()).sum(0)
    expected_p = p.transpose(0, 1)[-2:].reshape(2, ROWS, 2, PAGE).transpose(1, 2).contiguous()
    expected_score = score.reshape(ROWS, pairs, 2, PAGE).permute(1, 2, 0, 3)[-2:]
    return expected_score, expected_p, pairwise, numerator


@torch.inference_mode()
def launch(data, arm, context, missing=None, *, calculate=True, capture_call=False):
    table = data["table"].clone()
    if missing is not None:
        table[0, missing] = -1
    q, k, v, qs, ks, query_offsets = (data[name].npu() for name in ("q", "k", "v", "qs", "ks", "offsets"))
    original = torch.full((QUERY, HEADS, PAGE), 91, dtype=torch.int8, device=q.device)
    original[:64, :2, :].copy_(q.reshape(64, 2, PAGE))
    q = original
    raw_scales = torch.full((QUERY, HEADS), 0.75, dtype=torch.float32, device=q.device)
    raw_scales[:64, :2].copy_(qs.reshape(64, 2))
    qs = raw_scales
    packed = (data["ks"].float().contiguous() / 64).view(torch.int32).bitwise_and(-8192).long().view(torch.float32).npu()
    lengths = torch.tensor([QUERY + context], dtype=torch.int32, device=q.device)
    elements, guard = 4 * ROWS * PAGE, 4096
    score_storage = torch.full((elements + 2 * guard,), 31337, dtype=torch.int32, device=q.device)
    scores = score_storage[guard:guard + elements].view(2, 2, ROWS, PAGE)
    protected = torch.full((elements + 2 * guard,), -10, dtype=torch.bfloat16, device=q.device)
    p = protected[guard:guard + elements].view(2, 2, ROWS, PAGE)
    den = torch.full((ROWS,), float("nan"), dtype=torch.float32, device=q.device)
    right = torch.full_like(den, float("nan"))
    num = torch.full((ROWS, PAGE), float("nan"), dtype=torch.float32, device=q.device)
    args = (
        q, k, v.bfloat16(), qs, ks, table.npu(), lengths, query_offsets, scores, p, right, den, num, 0,
        QUERY // 64, 32, QUERY, KEYS, QUERY, HEADS, KV_HEADS, k.shape[0], table.stride(0), table.shape[1],
        table.shape[1] // 2, SCALE, carried.FIXED_ANCHOR_PROBABILITY_BITS,
    )
    grid = (1, 1, 1)
    base = carried.token_prefill_carried.warmup(
        *args, grid=grid, num_warps=4, num_stages=1, multibuffer=False, disable_auto_inject_block_sync=True,
    )
    assert sha256(base.asm["npubin"]).hexdigest() == FACTORY_SHA
    binary = BINARIES[arm]
    kernel = loaded(base, binary)
    digest = sha256(binary.read_bytes()).hexdigest()
    assert sha256(kernel.asm["npubin"]).hexdigest() == digest
    if arm == "control":
        assert digest == BASELINE_SHA
    print("FLAGOS_UB_LAYOUT_TILE", arm, context, missing, digest, flush=True)
    def call():
        kernel[grid](*args[:4], packed, *args[5:])

    if capture_call:
        return capture(call), call
    call()
    torch.npu.synchronize()
    if not calculate:
        return {}

    ref_score, ref_p, ref_den, ref_num = reference(data, table, context)
    got_score = scores.cpu().flatten().view(torch.float16)[:scores.numel()].view_as(ref_score)
    observed_p = p.cpu().float()
    assert torch.equal(got_score, ref_score), (arm, context, missing, "scores",
                                               int((got_score == ref_score).sum()))
    assert (score_storage[:guard] == 31337).all().item()
    assert (score_storage[-guard:] == 31337).all().item()
    assert torch.equal(observed_p, ref_p), (arm, context, missing, "probabilities",
                                             int((observed_p == ref_p).sum()))
    assert (protected[:guard] == -10).all().item() and (protected[-guard:] == -10).all().item()
    got_den = den.cpu()
    denom_error = relative_l2(got_den, ref_den)
    num_error = relative_l2(num.cpu(), ref_num)
    assert all(0 <= error < 0.01 for error in (denom_error, num_error))
    return {"context": context, "missing": missing, "binary_sha256": digest,
            "matched_scores": ref_score.numel(), "matched_probabilities": ref_p.numel(),
            "intact_guard_values": 4 * guard,
            "den_l2": denom_error, "num_l2": num_error}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--simulate", choices=tuple(BINARIES))
    args = cli.parse_args()
    torch.npu.set_device(0)
    inputs = torch.load("/staged/tile_inputs.pt", map_location="cpu", weights_only=True)
    if args.simulate:
        launch(inputs, args.simulate, 896, calculate=False)
    else:
        scenarios = ((448, None), (768, None), (832, None), (896, None), (960, None),
                     (896, 6), (960, 7), (24512, None), (24512, 190), (24512, 191))
        outputs = {arm: [launch(inputs, arm, c, m) for c, m in scenarios] for arm in BINARIES}
        measurements = {}
        for context in (896, 24512):
            captures = {arm: launch(inputs, arm, context, capture_call=True) for arm in BINARIES}
            graphs = {arm: replay for arm, (replay, _) in captures.items()}
            samples = timed_arms(graphs, rounds=24)
            measurements[str(context)] = {"samples_ms": samples,
                                          "median_ms": {arm: median(row) for arm, row in samples.items()}}
        profiles = {}
        for arm, (_, call) in captures.items():
            result = {}
            for metric in ("ResourceConflictRatio", "PipeUtilization"):
                detail = profile(ROOT / (arm + "-" + metric), call, metric)
                path = ROOT / detail["csv"]
                with path.open() as stream:
                    rows = [row for row in csv.DictReader(stream) if "token_prefill_carried" in row["Name"]]
                assert len(rows) == 3, (arm, metric, len(rows))
                result[metric] = {"trace": detail, "samples": rows}
            profiles[arm] = result
        report = {"cases": outputs, "timing": measurements, "profiles_96_pairs": profiles}
        (ROOT / "tile-report.json").write_text(json.dumps(report, indent=2) + "\n")
