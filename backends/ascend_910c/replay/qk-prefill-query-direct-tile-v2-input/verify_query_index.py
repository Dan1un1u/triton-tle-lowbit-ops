"""Measure QK and P agreement for nonzero query and head offsets."""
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
def launch(data, arm, context, tile_offset, groups):
    table = data["table"]
    k, v, ks, query_offsets = (data[name].npu() for name in ("k", "v", "ks", "offsets"))
    tiles, workspace = QUERY // 64, 32
    output_tasks = (groups - 1) * tiles + tile_offset + 1
    slot_tasks = (groups - 1) * workspace + 1
    q_shape = (QUERY, HEADS, PAGE) if arm == "direct" else (output_tasks, ROWS, PAGE)
    q = torch.full(q_shape, 91, dtype=torch.int8, device=k.device)
    qs = torch.zeros((output_tasks, ROWS), dtype=torch.float32, device=k.device)
    group_data = []
    for group in range(groups):
        inputs = dict(data, q=data["q"].roll(group, dims=0))
        group_data.append(inputs)
        task = group * tiles + tile_offset
        if arm == "direct":
            first = tile_offset * 64
            q[first:first + 64, 2 * group:2 * group + 2].copy_(inputs["q"].reshape(64, 2, PAGE).npu())
        else:
            q[task].copy_(inputs["q"].npu())
        qs[task].copy_(data["qs"].npu())
    packed = (data["ks"].float().contiguous() / 64).view(torch.int32).bitwise_and(-8192).long().view(torch.float32).npu()
    lengths = torch.tensor([QUERY + context - 64 * tile_offset], dtype=torch.int32, device=q.device)
    scores = torch.full((slot_tasks, 2, 2, ROWS, PAGE), 31337, dtype=torch.int32, device=q.device)
    p = torch.full((slot_tasks, 2, 2, ROWS, PAGE), -10, dtype=torch.bfloat16, device=q.device)
    den = torch.full((output_tasks, ROWS), float("nan"), dtype=torch.float32, device=q.device)
    right = torch.full_like(den, float("nan"))
    num = torch.full((tiles * (HEADS // 2), ROWS, PAGE), float("nan"), dtype=torch.float32, device=q.device)
    args = (
        q, k, v.bfloat16(), qs, ks, table.npu(), lengths, query_offsets, scores, p, right, den, num, tile_offset,
        tiles, workspace, QUERY, KEYS, QUERY, HEADS, KV_HEADS, k.shape[0], table.stride(0), table.shape[1],
        table.shape[1] // 2, SCALE, carried.FIXED_ANCHOR_PROBABILITY_BITS,
    )
    grid = (1, groups, 1)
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
    kernel[grid](*args[:4], packed, *args[5:])
    torch.npu.synchronize()
    observed_scores = scores.cpu().flatten().view(torch.float16)[:scores.numel()].view_as(scores)
    p, den, num = p.cpu().float(), den.cpu(), num.cpu()
    outputs = []
    for group, inputs in enumerate(group_data):
        task, slot = group * tiles + tile_offset, group * workspace
        ref_score, ref_p, ref_den, ref_num = reference(inputs, table, context)
        scores_match = int((observed_scores[slot] == ref_score).sum())
        probs_match = int((p[slot] == ref_p).sum())
        row = {"group": group, "tile_offset": tile_offset, "context": context, "binary_sha256": digest,
               "matched_scores": scores_match, "matched_probabilities": probs_match,
               "den_l2": relative_l2(den[task], ref_den), "num_l2": relative_l2(num[task], ref_num)}
        print("FLAGOS_QUERY_DIRECT_INDEX", arm, row, flush=True)
        assert scores_match == ref_score.numel() and probs_match == ref_p.numel(), (arm, row)
        assert 0 <= row["den_l2"] < 0.01 and 0 <= row["num_l2"] < 0.01, (arm, row)
        outputs.append(row)
    return outputs


if __name__ == "__main__":
    torch.npu.set_device(0)
    inputs = torch.load("/staged/tile_inputs.pt", map_location="cpu", weights_only=True)
    scenarios = ((896, 0, 2), (896, 1, 1), (896, 8, 2))
    outputs = {arm: [row for scenario in scenarios for row in launch(inputs, arm, *scenario)] for arm in BINARIES}
    (ROOT / "tile-report.json").write_text(json.dumps(outputs, indent=2) + "\n")
