"""Compare common page assignments at a fixed Q512 tile. Offline upper-information screen."""

import json

import torch
from screen import LAYERS, ROOT, summary


def screen(d, offset):
    q = d["full_q"][:, offset : offset + 64].reshape(2, 512, 128).float()
    qs = d["full_qs"][:, offset : offset + 64].reshape(2, 512, 1)
    n = d["context"]
    k = d["k"].transpose(0, 1).reshape(2, n, 128).float()
    v = d["v"].permute(1, 0, 3, 2).reshape(2, n, 128).float()
    ks = d["ks"].transpose(0, 1).reshape(2, 1, n)
    vs = d["vs"].transpose(0, 1).reshape(2, 1, n)
    end = n - 8192 + offset + torch.arange(64).repeat_interleave(8)
    s = ((q @ k.mT) * ((qs * d["scale"]) * ks)).masked_fill(
        torch.arange(n)[None, :] > end[:, None], -torch.inf
    )
    p = s.softmax(-1)
    w = (p * vs).unflatten(-1, (-1, 128))
    ref = (p * vs) @ v
    peak = w.amax(-1).clamp_min(1.0e-30)
    rel = peak / peak.amax(-1, keepdim=True)
    out = {}
    # 64 consecutive tokens in one head
    ranks = rel.reshape(2, 64, 8, 256).amax(1).argsort(dim=-1, descending=True).argsort(dim=-1)
    ranks = ranks[:, None].expand(-1, 64, -1, -1).reshape_as(rel)
    for top, span in [
        (0, 16),
        (8, 32),
        (16, 16),
        (16, 8),
        (32, 8),
        (32, 4),
        (64, 4),
        (0, 2),
        (16, 2),
        (0, 1),
    ]:
        tags = torch.where(ranks < top, ranks, top + (ranks - top) // span)
        caps = torch.zeros_like(peak).scatter_reduce_(-1, tags, peak, "amax")
        step = caps.gather(-1, tags).unsqueeze(-1) / 255
        pred = (((w / step).round() * step).flatten(-2)) @ v
        out[f"{top}_{span}"] = torch.stack(((pred - ref).square().sum(-1), ref.square().sum(-1)), -1)
    return out


if __name__ == "__main__":
    torch.set_num_threads(8)
    groups = {}
    for l in LAYERS:
        for rank in [0, 1]:
            d = torch.load(ROOT / f"pv-32768-{rank}-{l:02d}.pt", map_location="cpu", weights_only=True)
            assert d["full_q"].numel() == 2 * 8192 * 8 * 128
            for name, val in screen(d, 8128).items():
                groups.setdefault(name, []).append(val)
    print(
        json.dumps(
            {"context": 32768, "offset": 8128, "metrics": {k: summary(v) for k, v in groups.items()}},
            allow_nan=False,
        )
    )
