"""Matched-QK projected V screen, distinct from implementation correctness."""

import json
import sys

import torch

from pv_policy import CONTEXTS, PLANS, resolve


def load(root, n, rank, layer):
    d = torch.load(
        f"/{root}/pv-{n}-{rank}-{layer:02d}.pt",
        weights_only=True,
        mmap=True,
        map_location="cpu",
    )
    assert (n, rank, layer) == (d["context"], d["rank"], d["layer"])
    return d


def raw(root, n, rank, layer):
    return torch.cat(
        [load(root, i, rank, layer)["projected"].cuda() for i in CONTEXTS if i <= n]
    ).float()


def inputs(n, rank, layer, pinned=None):
    d = load("fixtures", n, rank, layer)
    x = raw("fixtures", n, rank, layer)
    scale = (
        raw("cal", 32768, rank, layer).abs().amax(0).clamp_min(1e-12) / 127
        if pinned is None
        else pinned
    )
    u = (x / scale).round()
    codes = u.clamp(-127, 127)
    center = (codes[:8192].mean(0) * (15 / 16)).round()
    dyn = d["v"].cuda().float() * d["vs"].cuda()[:, :, None, :]
    dyn = dyn.permute(0, 3, 1, 2).reshape_as(x)
    mismatch = (dyn - x).norm() / x.norm()
    assert mismatch < 0.1, mismatch
    return (
        d,
        x,
        scale,
        codes,
        center,
        [
            mismatch,
            (u.abs() > 127).float().mean(),
            (((codes - center) > 127) | ((codes - center) < -128)).float().mean(),
        ],
    )


def sample(n, rank, layer, pinned=None, diagnose=False, signed=False):
    tier = resolve("select", layer, n)
    if tier == "fast":
        return
    plan = PLANS[tier]
    d, x, scale, codes, center, diag = inputs(n, rank, layer, pinned)
    poses = torch.tensor(d["positions"], device="cuda").repeat_interleave(8) + n - 8192
    tokens = torch.arange(n, device="cuda")
    pages = tokens[::128] // 128
    protected = (pages < plan.prefix) | (pages > poses[:, None] // 128 - plan.suffix)
    offset = (torch.arange(128, device="cuda") * 5 % 16).float() * 16 + 8
    metrics = {}
    methods = "ABCDEG" if pinned is None else "ABC"
    if signed:
        methods = "ABCFEX"
    if diagnose:
        # U is a hypothetical wide centered operand, not an INT8 candidate.
        # H only uses prefix extrema already available to causal inference.
        methods = "BCUH"
        lo = codes[:8192].amax(0) - 127
        hi = codes[:8192].amin(0) + 128
        bounded = torch.minimum(torch.maximum(center, lo), hi)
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
        truth = w.flatten(1) @ x[:, g] / den
        factor = w.sum(-1, keepdim=True).clamp_min(1e-30) / 1024
        edge_p = (w / factor).half().float().transpose(0, 1)
        for name in methods:
            c = center[g] if name in "CDEUX" else 0
            if name == "H":
                c = bounded[g]
            sv = scale[g] if name not in "AG" else 1
            if name in "AG":
                vc = d["v"][:, g].cuda().float().transpose(1, 2).contiguous()
                vs = d["vs"][:, g].cuda().float()
                edge = vc * vs[:, :, None]
                z = w * vs
            else:
                edge = (codes[:, g] - c).reshape(-1, 128, 128)
                vc = edge if name in "UX" else edge.clamp(-128, 127)
                z = w
            f = torch.bmm(edge_p, edge.half().float()).transpose(0, 1) * factor
            peak = z.amax(-1, keepdim=True).clamp_min(1e-30)
            levels = 127 if name in "EGFX" else 255
            if name in "ABCUH":
                p = ((z * (65280 / peak) + offset).round() / 256).floor().clamp(0, 255)
                correction = ((offset - 128) @ vc / 1024).round()
            else:
                p = (z * (levels / peak)).round().clamp(0, levels)
                correction = 0
            core = torch.bmm(p.transpose(0, 1), vc).transpose(0, 1) - correction
            total = torch.where(protected[:, :, None], f, core * (peak / levels)).sum(1)
            out = (total / den + c) * sv
            ideal = (w.flatten(1) @ edge.flatten(0, 1) / den + c) * sv
            vals = torch.stack(
                (
                    (out - truth).square().sum(),
                    truth.square().sum(),
                    (out - ideal).square().sum(),
                    ideal.square().sum(),
                    (ideal - truth).square().sum(),
                )
            )
            metrics[name] = metrics.get(name, 0) + vals
    print(
        json.dumps(
            {
                "n": n,
                "rank": rank,
                "layer": layer,
                "tier": tier,
                "diag": torch.stack(diag).tolist(),
                "metrics": {k: v.tolist() for k, v in metrics.items()},
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    if sys.argv[1] == "calibration":
        from transfer_calibration import run

        run()
    elif sys.argv[1] in ("pinned", "residual", "signed"):
        from kv_910 import tables

        scales = [tables("/kv", rank)[1] for rank in range(2)]
        for n in map(int, sys.argv[2:]):
            for layer in range(48):
                for rank in (0, 1):
                    sample(
                        n,
                        rank,
                        layer,
                        scales[rank][layer],
                        sys.argv[1] == "residual",
                        sys.argv[1] == "signed",
                    )
    elif sys.argv[1] == "screen":
        for n in map(int, sys.argv[2:]):
            for layer in range(48):
                for rank in (0, 1):
                    sample(n, rank, layer)
    elif sys.argv[1] == "core":
        from transfer_core import run

        run(*map(int, sys.argv[2:]))
    else:
        raise ValueError("Expected screen, calibration or core")
