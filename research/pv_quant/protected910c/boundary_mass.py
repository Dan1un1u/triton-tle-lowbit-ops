"""Diagnose the guard on the Layer 2 replay of LongBench example 76. No timing, no KV export."""

import argparse
import json
import math
from pathlib import Path

import torch

from contract import affine_input, score_reference
from full_reference import load


@torch.no_grad()
def log_mass(x, product, rows):
    """Same FP16 scores, unrounded exponential sums vs. the normalized 512-key sums.

    This is a numerical model. Device elementary instruction and reduction order
    can differ. Compare the tile decisions with the actual replay independently.
    """
    z = x.reshape(len(x), -1, 512).half()
    pages = torch.arange(z.shape[1])[None, :]
    inside = (pages > 0) & (pages < ((rows[:, None] + 24576) // 512))
    peak = z.amax(-1, True).clamp_min(-80.0)
    sources = torch.where(inside[..., None], product.reshape_as(z), z.float())
    shift = (sources - (peak - 5.53125).float()).half()
    a = shift.float().exp().half().view(len(x), -1, 4, 128)
    b = (a[:, :, 0] + a[:, :, 1]) + (a[:, :, 2] + a[:, :, 3])
    v = ((b.float().sum(-1) * 0.5).half().float() * 2).clamp_min(0.0)
    old = x.logsumexp(1)
    new = (v.log() + peak.squeeze(-1).float()).logsumexp(1) - 5.53125
    return old, new


@torch.no_grad()
def check(path):
    model = json.loads((path / "c8-result.json").read_bytes())
    assert model["pv"]["panel_case"] == 76 and model["pv"]["capture"]
    rank = 1
    layer = 2
    ctx = 32768
    (real,) = [
        row
        for w in model["pv_shadow"]
        if w["rank"] == rank
        for row in w["checks"]
        if row["context"] == ctx and row["layer"] == layer
    ]
    src = path / "pv-r1"
    cache = load(src / "cache-2.pt")
    sample = load(src / "rows-2-32768.pt")
    old = torch.empty(8192, 16)
    new = torch.empty_like(old)
    for group in (0, 1):
        k = cache["k"][:, group].permute(0, 2, 1, 3).contiguous().view(ctx, 128).float()
        col = torch.arange(ctx)
        for head in range(8 * group, 8 * group + 8):
            q = sample["qc"][:, head].float()
            for lo in range(0, 8192, 64):
                ix = torch.arange(lo, lo + 64)
                qs = sample["qs"][ix, head].contiguous()
                dot = q[ix] @ k.T
                mask = col[None, :] > ix[:, None] + 24576
                scaled = score_reference(dot, qs[:, None], False).masked_fill_(
                    mask, -torch.inf
                )
                product = affine_input(dot, qs, False)
                a, b = log_mass(scaled, product, ix)
                old[ix, head] = a
                new[ix, head] = b

    def tiles(v):
        t = v.reshape(128, 64, 8, 2).permute(2, 0, 1, 3).reshape(1024, -1)
        return (t.min(1).values >= -40) & (t.max(1).values <= 52)

    assert torch.isfinite(old).all() and torch.isfinite(new).all()
    one, two = tiles(old), tiles(new)
    diff = new - old
    result = {
        "input": model["pv"]["panel_prompt"],
        "observed": {
            "l2": real["l2"],
            "rejects": real["rejects"],
            "flag_diff": real["flag_diff"],
        },
        "modeled": {
            "rows": old.numel(),
            "max_abs_log_mass_delta": float(diff.abs().max()),
            "median_abs_log_mass_delta": float(diff.abs().median()),
            "legacy_rejections": int((~one).sum()),
            "mixed_rejections": int((~two).sum()),
            "changed_tiles": int((one != two).sum()),
            "within_0.02": int((abs(old - 52.0) < 0.02).sum()),
            "old_max": float(old.max()),
            "old_min": float(old.min()),
            "closest_to_limit": [],
        },
    }
    flat = old.reshape(-1)
    for index in torch.topk((flat - 52).abs(), 8, largest=False).indices.tolist():
        pos, head = divmod(index, 16)
        result["modeled"]["closest_to_limit"].append(
            [pos, head, float(flat[index]), float(new[pos, head])]
        )
    assert math.isfinite(result["modeled"]["max_abs_log_mass_delta"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    print(json.dumps(check(args.folder), sort_keys=True, allow_nan=False))
