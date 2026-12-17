"""Compare common page assignments at a fixed Q512 tile. Offline upper-information screen."""

import json

import torch
from screen import LAYERS, ROOT, summary


def screen(d, offset):
    q = d["full_q"][:, offset : offset + 512, 0].reshape(2, 512, 128).float()
    qs = d["full_qs"][:, offset : offset + 512, 0].reshape(2, 512, 1)
    n = d["context"]
    k = d["k"].transpose(0, 1).reshape(2, n, 128).float()
    v = d["v"].permute(1, 0, 3, 2).reshape(2, n, 128).float()
    ks = d["ks"].transpose(0, 1).reshape(2, 1, n)
    vs = d["vs"].transpose(0, 1).reshape(2, 1, n)
    end = n - 8192 + offset + torch.arange(512)
    s = ((q @ k.mT) * ((qs * d["scale"]) * ks)).masked_fill(
        torch.arange(n)[None, :] > end[:, None], -torch.inf
    )
    p = s.softmax(-1)
    w = (p * vs).unflatten(-1, (-1, 128))
    ref = (p * vs) @ v
    peak = w.amax(-1).clamp_min(1.0e-30)
    rel = peak / peak.amax(-1, keepdim=True)
    out = {}
    # Shared permutation on one whole same-head chunk. Identity 0 first, then latest pages first.
    idx = torch.arange(256)
    edge = torch.where(idx == 0, idx, 256 - idx)
    scores = {
        "max": rel.amax(1),
        "mean": rel.mean(1),
        "l2": rel.square().mean(1),
        "log": rel.log().mean(1),
        "edge": -edge.expand(2, -1),
    }
    for mode, score in scores.items():
        ranks = score.argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)[:, None].expand_as(rel)
        for layout in ("geo", "fine", "uniform", "front"):
            if layout == "geo":
                tags = torch.where(ranks == 0, 0, ranks.clamp_min(1).float().log2().floor().long() + 1)
            elif layout == "fine":
                tags = torch.where(
                    ranks < 8, ranks, 8 + ((ranks - 4).float().clamp_min(1).log2().floor().long() - 2)
                )
            elif layout == "uniform":
                tags = ranks // 32
            else:
                tags = torch.where(ranks < 8, ranks, 8 + (ranks - 8) // 32)
            caps = torch.zeros_like(peak).scatter_reduce_(-1, tags, peak, "amax")
            step = caps.gather(-1, tags).unsqueeze(-1) / 255
            pred = (((w / step).round() * step).flatten(-2)) @ v
            out[mode + "_" + layout] = torch.stack(((pred - ref).square().sum(-1), ref.square().sum(-1)), -1)
    return out


if __name__ == "__main__":
    torch.set_num_threads(8)
    groups = {}
    for l in LAYERS:
        for rank in [0, 1]:
            d = torch.load(ROOT / f"pv-32768-{rank}-{l:02d}.pt", map_location="cpu", weights_only=True)
            assert d["full_q"].numel() == 2 * 8192 * 8 * 128
            for name, val in screen(d, 7680).items():
                groups.setdefault(name, []).append(val)
    print(
        json.dumps(
            {"context": 32768, "offset": 7680, "metrics": {k: summary(v) for k, v in groups.items()}},
            allow_nan=False,
        )
    )
