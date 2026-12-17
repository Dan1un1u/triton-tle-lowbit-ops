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
    for count in (1, 8, 512, -8, -64):
        by_head = count < 0
        count = abs(count)
        order = rel.view(2, 64, 8, -1).transpose(1, 2) if by_head else rel
        mx = order.reshape(-1, count, n // 128).amax(1)
        remain = mx
        tags = torch.zeros_like(mx, dtype=torch.long)
        for i in range(15):
            m = remain.amax(-1, keepdim=True)
            hit = remain >= m * 0.5
            tags = torch.where((remain > 0) & hit, i, tags)
            remain = torch.where(hit, 0.0, remain)
        tags = torch.where(remain > 0, 15, tags)
        for num in (6, 8, 16):
            idx = tags.clamp_max(num - 1).repeat_interleave(count, dim=0).reshape_as(peak)
            if by_head:
                idx = idx.reshape(2, 8, 64, -1).transpose(1, 2).reshape_as(peak)
            caps = torch.zeros(2, 512, num).scatter_reduce_(-1, idx, peak, "amax")
            step = caps.gather(-1, idx).unsqueeze(-1) / 255.0
            pred = (((w / step).round() * step).flatten(-2)) @ v
            out[("head" if by_head else "q") + f"{count}_g{num}"] = torch.stack(
                ((pred - ref).square().sum(-1), ref.square().sum(-1)), -1
            )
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
