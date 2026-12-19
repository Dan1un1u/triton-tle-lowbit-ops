"""Estimate propagation of PV error on frozen 910C traces. Not hardware timing."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from contract import affine_input, reference, score_reference


def load(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


@torch.inference_mode()
def sample(job):
    root, rank, layer, ctx, count = job
    path = root / f"pv-r{rank}"
    cache = load(path / f"cache-{layer}.pt")
    rows = load(path / f"rows-{layer}-{ctx}.pt")
    idx = torch.linspace(0, 8191, count).round().long()
    last = idx + ctx - 8192
    norm = float(rows["bf"][idx].float().square().sum())
    errors = {}

    def compare(key, pred, truth):
        n = float((pred.bfloat16().float() - truth).square().sum())
        errors[key] = errors.get(key, 0.0) + n

    for g in range(2):

        def flatten(key, g=g):
            return (
                cache[key][: ctx // 512, g]
                .permute(0, 2, 1, 3)
                .reshape(ctx, 128)
                .float()
            )

        k, v = flatten("k"), flatten("v")
        s = cache["sv"][g].float()
        head = slice(g * 8, g * 8 + 8)
        ref = rows["bf"][idx, head].reshape(-1, 128).float()
        q = rows["qc"][idx, head].reshape(-1, 128).float()
        qs = rows["qs"][idx, head].reshape(-1, 1)
        dot = q @ k.T
        scores = score_reference(dot, qs, ctx == 16384)
        pos = last.repeat_interleave(8)
        scores.masked_fill_(torch.arange(ctx)[None, :] > pos[:, None], -torch.inf)
        p = scores.softmax(-1)
        compare("exact_p", p @ v * s, ref)
        compare("exact_v", p @ (v * s).bfloat16().float(), ref)
        whole = p.amax(-1, True).clamp_min(1e-30)
        for n in (127, 255):
            compare(f"row_{n}", ((p * (n / whole)).round() @ v) * (whole / n) * s, ref)
        # Weight quantization in the original 128-key T150 design adapted to
        # C8 channel-scaled V. Apply each query's causal mask before summing.
        pp = p.reshape(len(p), -1, 128)
        peak = pp.amax(-1, True).clamp_min(1e-30)
        offset = (torch.arange(128) * 5 % 16) * 16 + 8
        z = ((pp * (65280.0 / peak) + offset).round() / 256).floor().clamp(0, 255)
        coded = (z - ((offset - 128) / 1024.0)) * peak / 255.0
        for front, back in ((2, 2), (2, 8), (2, 16)):
            keep = (torch.arange(ctx // 128)[None, :] < front) | (
                torch.arange(ctx // 128)[None, :] + back > pos[:, None] // 128
            )
            compare(
                f"T150_{front}_{back}",
                torch.where(keep[..., None], pp, coded).view_as(p) @ v * s,
                ref,
            )
        fused = affine_input(dot, qs, ctx == 16384)
        for front, back in ((0, 0), (1, 1), (1, 2), (1, 3)):
            for bins in (8, 16):
                pred = reference(
                    scores,
                    v,
                    s,
                    pos - ctx + 8192,
                    unscaled=fused,
                    first_pages=front,
                    recent_pages=back,
                    bins=bins,
                )
                compare(f"hw{bins}_{front}_{back}", pred, ref)
        for coeff in (0.25, 0.5, 1.0):
            pred = reference(
                scores, v, s, pos - ctx + 8192, unscaled=fused, correction=coeff
            )
            compare(f"hw16corr_{coeff}", pred, ref)
        compare(
            "uniform",
            reference(scores, v, s, pos - ctx + 8192, unscaled=fused, bins=1),
            ref,
        )
    return {"layer": layer, "rank": rank, "ctx": ctx, "err": errors, "norm": norm}


def summary(rows):
    for key in rows[0]["err"]:
        pooled = (
            sum(r["err"][key] for r in rows) / sum(r["norm"] for r in rows)
        ) ** 0.5
        parts = sorted(
            ((r["err"][key] / r["norm"]) ** 0.5, r["layer"], r["rank"]) for r in rows
        )
        print(
            f"{key:18s} {pooled * 100:.4f}% worst {parts[-1][0] * 100:.3f}% {parts[-1][1:]} failed {sum(t[0] >= 0.01 for t in parts)}",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--samples", type=int, default=16)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--context", type=int, default=32768)
    cli.add_argument("--layers", type=int, nargs="+", default=list(range(48)))
    cli.add_argument("--data", type=Path, default=Path("/data"))
    cli.add_argument("--output", type=Path, default=Path("/out/screen.json"))
    args = cli.parse_args()
    jobs = [
        (args.data, r, l, args.context, args.samples)
        for l in args.layers
        for r in range(2)
    ]
    with get_context("fork").Pool(args.workers) as pool:
        result = []
        for record in pool.imap(sample, jobs):
            result.append(record)
            if len(result) % 16 == 0:
                print(len(result), flush=True)
    args.output.write_text(json.dumps(result))
    summary(result)
