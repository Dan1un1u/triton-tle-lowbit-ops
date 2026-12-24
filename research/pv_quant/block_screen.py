"""Compare sharing spans using fixed QK and unquantized real V, in float units."""

import json
import sys

import torch

from kv_910 import tables
from pv_policy import PLANS, resolve
from transfer import inputs


def trial(n, rank, lid, sv):
    tier = resolve("select", lid, n)
    if tier == "fast":
        return
    d, x, _sc, _codes, _center, _ = inputs(n, rank, lid, sv)
    poses = torch.tensor(d["positions"], device="cuda").repeat_interleave(8) + n - 8192
    tokens = torch.arange(n, device="cuda")
    pages = tokens[::128] // 128
    plan = PLANS[tier]
    protect = (pages < plan.prefix) | (pages > poses[:, None] // 128 - plan.suffix)
    metrics = {}
    phase = (torch.arange(128, device="cuda") * 5 % 16).float() * 16 + 8
    for g in range(2):
        q = d["q"][g].cuda().reshape(-1, 128).float()
        k = d["k"][:, g].cuda().reshape(-1, 128).float()
        s = (q @ k.T) * (
            d["qs"][g].cuda().reshape(-1, 1)
            * d["scale"]
            * d["ks"][:, g].cuda().flatten()[None, :]
        )
        s.masked_fill_(tokens > poses[:, None], -torch.inf)
        w = (s - s.amax(-1, keepdim=True)).exp().view(len(q), -1, 128)
        den = w.sum((1, 2))[:, None]
        v = x[:, g]
        truth = w.flatten(1) @ v / den
        factor = w.sum(-1, keepdim=True).clamp_min(1e-30) / 1024
        wp = (w / factor).half().float().transpose(0, 1)
        peak = w.amax(-1, keepdim=True).clamp_min(1e-30)
        p = (w * (127 / peak)).round().clamp(0, 127).transpose(0, 1)
        dyn = (
            (d["v"][:, g].cuda().float() * d["vs"][:, g].cuda().float()[:, None, :])
            .transpose(1, 2)
            .reshape_as(v)
        )
        for name, base in [("raw", v), ("cache", dyn)]:
            prefix = base[256:8192]
            avg = prefix.mean(0)
            top = prefix.amax(0)
            bottom = prefix.amin(0)
            std = prefix.std(0, unbiased=False)
            if name == "cache":
                full = base[:8192]
                choices = [
                    ("inclusive", full.mean(0), full.abs().amax(0)),
                    ("abs255", avg, prefix.abs().amax(0)),
                ]
            else:
                choices = []
            for kind, shift, extent in choices + [
                ("mean", avg, torch.maximum(top - avg, avg - bottom)),
                ("mid", (top + bottom) * 0.5, (top - bottom) * 0.5),
                ("std4", avg, 4 * std),
                ("std6", avg, 6 * std),
                ("abs", avg, prefix.abs().amax(0)),
                ("plain", torch.zeros_like(avg), prefix.abs().amax(0)),
            ]:
                scale = extent.clamp_min(1e-5) / 127
                vf = ((base - shift) / scale).reshape(-1, 128, 128)
                vi = vf.round().clamp(-127, 127)
                e = torch.bmm(wp, vf.half().float()).transpose(0, 1) * factor
                if kind == "abs255":
                    pp = (
                        ((w * (65280 / peak) + phase).round() / 256)
                        .floor()
                        .clamp(0, 255)
                    )
                    corr = ((phase - 128) @ vi / 1024).round()
                    mid = (torch.bmm(pp.transpose(0, 1), vi).transpose(0, 1) - corr) * (
                        peak / 255
                    )
                else:
                    mid = torch.bmm(p, vi).transpose(0, 1) * (peak / 127)
                out = (
                    torch.where(protect[:, :, None], e, mid).sum(1) / den * scale
                    + shift
                )
                ideal = w.flatten(1) @ base / den
                a = torch.stack(
                    (
                        (out - truth).square().sum(),
                        truth.square().sum(),
                        (out - ideal).square().sum(),
                        ideal.square().sum(),
                        (ideal - truth).square().sum(),
                    )
                )
                metrics[name + kind] = metrics.get(name + kind, 0) + a
        for name, span, channel in [
            ("token", 1, 0),
            ("b16", 16, 0),
            ("b128", 128, 0),
            ("b512", 512, 0),
            ("c128", 128, 1),
            ("c512", 512, 1),
            ("c8192", 8192, 1),
            ("prefix", 8192, 2),
            ("static", 8192, 3),
            ("prefix_pad", 8192, 4),
        ]:
            if channel == 3:
                scale = sv[g][None, None, :]
            elif channel in (2, 4):
                scale = (
                    v[:span].abs().amax(0)[None, None, :].clamp_min(1e-12)
                    / 127
                    * (1.25 if channel == 4 else 1.0)
                )
            else:
                scale = (
                    v.reshape(-1, span, 128)
                    .abs()
                    .amax(1 if channel else (1, 2), keepdim=True)
                    .clamp_min(1e-12)
                    / 127
                )
            vi = (v.reshape(-1, span, 128) / scale).round().clamp(-127, 127)
            real = (vi * scale).reshape(-1, 128)
            if span < 128:
                z = w * scale.expand(-1, span, 1).reshape(-1, 128)
                peak1 = z.amax(-1, keepdim=True).clamp_min(1e-30)
                p1 = (z * (127 / peak1)).round().clamp(0, 127).transpose(0, 1)
                core = torch.bmm(p1, vi.reshape(-1, 128, 128)).transpose(0, 1) * (
                    peak1 / 127
                )
            else:
                core = torch.bmm(p, real.view(-1, 128, 128)).transpose(0, 1) * (
                    peak / 127
                )
            edge = (
                torch.bmm(wp, real.half().float().view(-1, 128, 128)).transpose(0, 1)
                * factor
            )
            out = torch.where(protect[:, :, None], edge, core).sum(1) / den
            ideal = w.flatten(1) @ real / den
            a = torch.stack(
                (
                    (out - truth).square().sum(),
                    truth.square().sum(),
                    (out - ideal).square().sum(),
                    ideal.square().sum(),
                    (ideal - truth).square().sum(),
                )
            )
            metrics[name] = metrics.get(name, 0) + a
    print(
        json.dumps(
            {
                "n": n,
                "rank": rank,
                "layer": lid,
                "metrics": {k: v.tolist() for k, v in metrics.items()},
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    for rank in range(2):
        sv = tables("/kv", rank)[1]
        for n in map(int, sys.argv[1:]):
            for lid in range(48):
                trial(n, rank, lid, sv[lid])
