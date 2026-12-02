"""Verify Q loaded from token-major INT8 storage in the carried prefill."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch_npu

from diagnose_prefix import loaded
from quant_attention import attention_ascend_carried as carried
from quant_attention.reference import relative_l2
from trace_carried import HEADS, KEYS, KV_HEADS, PAGE, QUERY, ROWS, SCALE


ROOT = Path("/result")
BINARIES = {"control": Path("/no-cap/no-cap.o"), "direct": ROOT / "query-direct.o"}
BASELINE_SHA = "622859d7d5e58b498c9add13285011a0c959026b0fbd99d8325a9e5d53ff259d"
FACTORY_SHA = "22909e660e5c46f658a5cd680e23877964123ada1d5caff0526ee001a2f8dee2"


def reference(data, table, context):
    page_ids = table[0, :8].long()
    available = (page_ids >= 0) & (page_ids < data["k"].shape[0])
    physical = torch.where(available, page_ids, 0)
    keys = data["k"][physical, 0].float().reshape(1024, 128)
    fixed = (data["ks"][physical, 0].flatten().contiguous() / 64).view(torch.int32).bitwise_and(-8192).view(torch.float32)
    score = ((data["q"].float() @ keys.T) * fixed[None, :]).half()
    logits = (score * (data["qs"] * (SCALE * 64)).half()[:, None]).float()
    visible = available.repeat_interleave(PAGE)[None, :] & (
        torch.arange(1024)[None, :] <= (torch.arange(ROWS)[:, None] // 2 + context)
    )
    weights = logits.masked_fill(~visible, -torch.inf).exp().reshape(ROWS, 4, 2, PAGE)
    pairwise = weights.sum(dim=2).sum(dim=-1).sum(dim=-1)
    p = weights.bfloat16().float().reshape(ROWS, 4, 256)
    numerator = (p.transpose(0, 1) @ data["v"][0, 0, :4].float()).sum(0)
    expected_p = p.transpose(0, 1)[-2:].reshape(2, ROWS, 2, PAGE).transpose(1, 2).contiguous()
    expected_score = score.reshape(ROWS, 4, 2, PAGE).permute(1, 2, 0, 3)[-2:]
    return expected_score, expected_p, pairwise, numerator


@torch.inference_mode()
def launch(data, arm, context, missing=None, *, calculate=True):
    table = data["table"].clone()
    if missing is not None:
        table[0, missing] = -1
    q, k, v, qs, ks, query_offsets = (data[name].npu() for name in ("q", "k", "v", "qs", "ks", "offsets"))
    if arm == "direct":
        original = torch.full((QUERY, HEADS, PAGE), 91, dtype=torch.int8, device=q.device)
        original[:64, :2, :].copy_(q.reshape(64, 2, PAGE))
        q = original
    packed = (data["ks"].float().contiguous() / 64).view(torch.int32).bitwise_and(-8192).long().view(torch.float32).npu()
    lengths = torch.tensor([QUERY + context], dtype=torch.int32, device=q.device)
    scores = torch.full((2, 2, ROWS, PAGE), 31337, dtype=torch.int32, device=q.device)
    p = torch.full((2, 2, ROWS, PAGE), -10, dtype=torch.bfloat16, device=q.device)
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
    print("FLAGOS_QUERY_DIRECT_TILE", arm, context, missing, digest, flush=True)
    kernel[grid](*args[:4], packed, *args[5:])
    torch.npu.synchronize()
    if not calculate:
        return {}

    ref_score, ref_p, ref_den, ref_num = reference(data, table, context)
    got_score = scores.cpu().flatten().view(torch.float16)[:scores.numel()].view_as(ref_score)
    assert torch.equal(got_score, ref_score), (arm, context, missing, "scores")
    assert torch.equal(p.cpu().float(), ref_p), (arm, context, missing, "probabilities")
    got_den = den.cpu()
    denom_error = relative_l2(got_den, ref_den)
    num_error = relative_l2(num.cpu(), ref_num)
    assert all(0 <= error < 0.01 for error in (denom_error, num_error))
    return {"context": context, "missing": missing, "binary_sha256": digest,
            "matched_scores": ref_score.numel(), "matched_probabilities": ref_p.numel(),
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
        scenarios = ((768, None), (832, None), (896, None), (960, None), (896, 6), (960, 7))
        outputs = {arm: [launch(inputs, arm, c, m) for c, m in scenarios] for arm in BINARIES}
        (ROOT / "tile-report.json").write_text(json.dumps(outputs, indent=2) + "\n")
