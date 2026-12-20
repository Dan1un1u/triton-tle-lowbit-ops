"""Measure only the rows whose *tile* decision changed in a diagnostic replay.

The fallback oracle uses an untruncated integer dot and the dequantized cache,
with neither rounded C8 score codes nor the candidate probability digits.
These values describe safety-threshold outliers, not whole-tensor errors.
"""

import argparse
import json
from pathlib import Path

import torch

from contract import center_reference, guarded_reference, score_reference


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def norm(output, baseline):
    num = float((output.double() - baseline.double()).square().sum())
    den = float(baseline.double().square().sum())
    assert den > 0
    return {"sq_error": num, "sq_norm": den, "l2": (num / den) ** 0.5}


def analyze(capture, replay, rank, layer, ctx):
    root = capture / f"pv-r{rank}"
    data = load(root / f"rows-{layer}-{ctx}.pt")
    cache = load(root / f"cache-{layer}.pt")
    panel = load(replay / f"rows-{rank}-{layer}-{ctx}.pt")
    assert panel["indices"].equal(torch.arange(8192)) and not panel["wide"]
    changed = panel["fallback"] != panel["c8_fallback"]
    ix, head = changed.nonzero(as_tuple=True)
    assert 0 < ix.numel() == head.numel() and ix.numel() % 128 == 0
    base = data["bf"][ix, head].float()
    new = panel["outputs"]["pv8"][ix, head].float()
    expected, ideal = torch.empty_like(new), torch.empty_like(new)
    for h in head.unique().tolist():
        who = head == h
        index = ix[who]
        group = h // 8
        k, v = [
            cache[t][: ctx // 512, group].permute(0, 2, 1, 3).reshape(ctx, 128).float()
            for t in ("k", "v")
        ]
        dot = data["qc"][index, h].float() @ k.T
        sc = data["qs"][index, h].float()
        scores = score_reference(dot, sc[:, None], False)
        future = torch.arange(ctx)[None, :] > index[:, None] + ctx - 8192
        scores.masked_fill_(future, -torch.inf)
        sv = cache["sv"][group].float()
        expected[who], _ = guarded_reference(
            scores,
            dot,
            sc,
            v,
            sv,
            center_reference(v),
            index,
            panel["fallback"][index, h],
            panel["c8_fallback"][index, h],
        )
        full = (dot * (sc[:, None] * (128**-0.5))).masked_fill_(future, -torch.inf)
        ideal[who] = full.softmax(-1) @ (v * sv).bfloat16().float()
    return {
        "rank": rank,
        "layer": layer,
        "context": ctx,
        "row_heads": len(ix),
        "flat_tiles": ((head // 2) * 128 + ix // 64).unique().tolist(),
        "extra_rejected_rows": int(panel["fallback"][changed].sum()),
        "candidate_c8": norm(new, base),
        "candidate_oracle": norm(new, expected),
        "c8_wide_score": norm(base, ideal),
        "candidate_wide_score": norm(new, ideal),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("replay", type=Path)
    cli.add_argument("--rank", type=int, default=1)
    cli.add_argument("--layer", type=int, default=2)
    cli.add_argument("--context", type=int, default=24576)
    args = cli.parse_args()
    with torch.inference_mode():
        print(
            json.dumps(
                analyze(args.capture, args.replay, args.rank, args.layer, args.context),
                allow_nan=False,
            )
        )
