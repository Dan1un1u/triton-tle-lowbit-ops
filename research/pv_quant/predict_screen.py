"""Compare common page assignments at a fixed Q512 tile. Offline upper-information screen."""

import json

import torch
from screen import LAYERS, ROOT, summary


def screen(d, offset, h):
    q = d["full_q"][:, offset : offset + 512, h].reshape(2, 512, 128).float()
    qs = d["full_qs"][:, offset : offset + 512, h].reshape(2, 512, 1)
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
    # Keep the last four causal pages separate, mostly visible history afterwards.
    i = torch.arange(256)
    tail = (i >= 252).float() * 2
    anchor = rel.amax(1) + tail
    temporal = torch.where(i >= 252, 512 - i, torch.where(i < 6, 254 - i, i - 4)).expand(2, -1).float()
    vsmax = vs.reshape(2, 256, 128).amax(-1)
    keymax = (k * ks.transpose(1, 2)).norm(dim=-1).reshape(2, 256, 128).amax(-1)
    vscore = vsmax / vsmax.amax(-1, keepdim=True) + tail
    kscore = keymax / keymax.amax(-1, keepdim=True) + tail

    # Four Q rows per 512 and one per 16 as possible probes to choose a common order.
    def probe(period):
        return rel[:, period - 1 :: period].amax(1) + tail

    def classify(name, score, span, top=16):
        order = score.argsort(dim=-1, descending=True, stable=True)
        tag = torch.where(i < top, i, top + (i - top) // span)
        rank = order.argsort(-1)[:, None].expand_as(peak)
        tags = tag[rank]

        def grouped_max(x):
            return torch.zeros_like(peak).scatter_reduce_(-1, tags, x, "amax").gather(-1, tags)

        cap = grouped_max(peak)

        def save(key, estimate):
            step = estimate.clamp_min(1e-30).unsqueeze(-1) * (1.0 / 255.0)
            approx = ((w / step).round().clamp(0, 255) * step).flatten(-2) @ v
            out[key] = torch.stack(((approx - ref).square().sum(-1), ref.square().sum(-1)), -1)

        save(name + "_exact", cap)
        if name not in ("t16", "t32", "q16_32"):
            return
        for num in (1, 4):
            hot = rank < top
            selected = hot | ((rank - top) % span < num)
            m = grouped_max(torch.where(selected, peak, 0.0))
            for scale in (1, 2, 4):
                save(f"{name}_first{num}_x{scale}", torch.where(hot, cap, m * scale))

    classify("t32", anchor, 32)
    classify("t16", anchor, 16)
    classify("q16_32", probe(16), 32)
    classify("q128_32", probe(128), 32)
    classify("edge", temporal, 32)
    classify("v", vscore, 32)
    classify("k", kscore, 32)
    classify("t64_4", anchor, 4, 64)
    return out


if __name__ == "__main__":
    torch.set_num_threads(8)
    groups = {}
    for l in LAYERS:
        for rank in [0, 1]:
            d = torch.load(ROOT / f"pv-32768-{rank}-{l:02d}.pt", map_location="cpu", weights_only=True)
            assert d["full_q"].numel() == 2 * 8192 * 8 * 128
            for name, val in screen(d, 7680, 0 if l in (0, 16, 32, 47) else 5).items():
                groups.setdefault(name, []).append(val)
    print(
        json.dumps(
            {"context": 32768, "offset": 7680, "metrics": {k: summary(v) for k, v in groups.items()}},
            allow_nan=False,
        )
    )
