"""Filter approximations on real rows before any hardware speed measurements.

The latency experiments use the compiled kernel, never this model of a page.
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from contract import affine_input, score_reference
from screen_pages import load, summary


def evaluate(x, scaled, v, sv, pos, ref, quick=False):
    nr, width = x.shape
    pages = width // 512
    visible = (pos // 512)[:, None]
    cur = torch.arange(pages)[None, :]
    edge = (cur == 0) | (cur >= visible)
    z = x.view(nr, pages, 512).half()
    scores = torch.where(edge[..., None], z.float(), scaled.view(nr, pages, 512))
    peak = z.amax(-1, True).clamp_min(-80.0)
    phase = torch.arange(512) * 5 % 16 / 16.0
    errors = {}

    def trial(key, mode="d16", gain=5.53125, protect=edge, subden=False, adjust=0.0):
        e0 = (scores - (peak - gain).float()).half().float().exp().half().float()
        inside = (~protect)[..., None]
        if mode.startswith(("rnd", "flr")):
            bins = int(mode[3:])
            delta = (((torch.arange(512) * 5) % bins + 0.5) / bins).half()
            if mode.startswith("rnd"):
                delta = delta - 0.5
                codes = (e0 + delta).half().float().round().clamp(0.0, 127.0)
            else:
                codes = (e0 + delta).half().float().floor().clamp(0.0, 127.0)
        elif mode == "fma":
            codes = (2 * e0 + phase - 128.0).half().float().floor().clamp(
                -128.0, 127.0
            ) + 128.0
            e0 *= 2.0
        elif mode == "pos":
            codes = e0.round().clamp(0.0, 127.0)
        elif mode == "interleave":
            codes = (e0 + phase - 0.5).half().float().round().clamp(0.0, 127.0)
        else:
            offset = (phase - 128.0) if mode == "d16" else -127.5
            codes = (e0 + offset).half().floor().float().clamp(-128.0, 127.0) + 128.0
        weights = torch.where(inside, codes, e0)
        true_m = (weights if subden else e0).sum(-1, True)
        coef = peak.float().exp()
        part = torch.bmm(
            weights.transpose(0, 1).contiguous(), v.view(pages, 512, 128)
        ).transpose(0, 1)
        if adjust:
            corr = ((phase - 0.46875) @ v.reshape(pages, 512, 128)) * adjust
            part = part - inside * corr.round()
        y = (
            ((part / 512).half().float() * coef).sum(1)
            * (sv * 512)
            / (true_m * coef).sum(1)
        )
        errors[key] = float((y.bfloat16().float() - ref).square().sum())

    trial("page_d16")
    trial("d16_gain", gain=4.8125)
    trial("centered_double", mode="fma", gain=4.8125)
    for mode in ("rnd16", "flr16", "rnd64", "flr64", "rnd128"):
        trial(mode, mode=mode, gain=4.8125)
    if quick:
        return errors
    trial("rne_signed", mode="pos", gain=4.8125)
    trial("rne_strata", mode="interleave", gain=4.8125)
    trial("fixed_255", mode="uniform")
    trial("encoded_sum", subden=True)
    trial("front_only", protect=(cur == 0))
    trial("current_only", protect=(cur >= visible))
    trial("none", protect=torch.zeros_like(edge))
    trial("recent2", protect=(cur == 0) | (cur + 1 >= visible))
    return errors


@torch.inference_mode()
def sample(job):
    root, rank, layer, ctx, n, quick = job
    folder = root / f"pv-r{rank}"
    cache = load(folder / f"cache-{layer}.pt")
    rows = load(folder / f"rows-{layer}-{ctx}.pt")
    idx = torch.linspace(0, 8191, n).round().long()
    pos = (idx + ctx - 8192).repeat_interleave(8)
    total = {}
    norm = float(rows["bf"][idx].float().square().sum())
    for g in range(2):
        k, v = (
            cache[key][: ctx // 512, g].permute(0, 2, 1, 3).reshape(ctx, 128).float()
            for key in ("k", "v")
        )
        sv = cache["sv"][g].float()
        sl = slice(8 * g, 8 * g + 8)
        q = rows["qc"][idx, sl].reshape(-1, 128).float()
        qs = rows["qs"][idx, sl].reshape(-1, 1)
        truth = rows["bf"][idx, sl].reshape(-1, 128).float()
        dot = q @ k.T
        scores = score_reference(dot, qs, ctx == 16384)
        scores.masked_fill_(torch.arange(ctx)[None, :] > pos[:, None], -torch.inf)
        affine = affine_input(dot, qs, ctx == 16384)
        for key, error in evaluate(scores, affine, v, sv, pos, truth, quick).items():
            total[key] = total.get(key, 0) + error
    return {"layer": layer, "rank": rank, "ctx": ctx, "err": total, "norm": norm}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--data", type=Path, default=Path("/data"))
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--out", type=Path, default=Path("/out/screen.json"))
    a = p.parse_args()
    jobs = [
        (a.data, rank, l, a.context, a.samples, a.fast)
        for l in range(48)
        for rank in (0, 1)
    ]
    with get_context("fork").Pool(a.workers) as pool:
        rows = pool.map(sample, jobs)
    summary(rows)
    a.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
