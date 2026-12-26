"""Offline grouping study restricted to the mixed interior of the P127 algorithm."""

import argparse
import json
import math
from pathlib import Path

import torch
from fixtures import encode, request
from survey import score_block


def one(raw, count, n, tail):
    q, qs = encode(raw[0])
    k, ks = encode(raw[1])
    v, vs = encode(raw[2])
    val = v.float() * vs[..., None]
    hist = val[256:8192]
    s = hist.abs().amax(0).clamp_min_(1.0e-5) * (1.0 / 127.0)
    c = hist.mean(0) / s
    vf = val.transpose(0, 1)
    residual = (val / s - c).transpose(0, 1)
    codes = residual.round().clamp_(-127, 127)
    idx = torch.linspace(0, 8191, count, device=q.device).round().long()
    z = score_block(q, qs, k, ks, idx)
    w = torch.exp2(z - z.amax(-1, keepdim=True))
    mass = w.sum(-1, keepdim=True)
    truth = torch.bmm(w, vf) / mass
    den = truth.square().sum()
    cols = torch.arange(n, device=q.device)
    end = n - 8192 + ((idx // 128 + 1) * 128).repeat_interleave(8) - tail
    mask = (cols >= 256) & (cols[None, :] < end[:, None])
    p = torch.where(mask[None], w, 0.0)
    edge = torch.bmm(w - p, residual) / mass
    total_shift = edge + c[:, None]

    def score(rnd):
        result = (torch.bmm(rnd, codes) / mass + total_shift) * s[:, None]
        return (truth - result).square().sum()

    err = {"v": score(p)}
    # Approximation: ideal floating rescaling of the INT32 partial after
    # every T=64 group. The HIP running-integer implementation may incur
    # additional error from rounding a prior accumulator on peak growth.
    for width in (128, 256, 512, 1024, 2048, 4096, n):
        groups = p.view(4, count * 8, n // width, width // 64, 64)
        mx = groups.amax(-1, keepdim=True).clamp_min_(1.0e-30)
        for mode in ("group", "past", "past2", "first"):
            if mode == "past":
                level = mx.cummax(-2).values
            elif mode == "past2":
                level = torch.exp2(mx.cummax(-2).values.log2().ceil())
            elif mode == "first":
                level = mx[:, :, :, :1] * 2.0
            else:
                level = mx.amax(-2, keepdim=True)
            step = level * (1.0 / 127)
            approx = (groups / step).round_().clamp_(0, 127) * step
            err[f"{mode}-{width}"] = score(approx.view_as(p))
    return dict(den=float(den), errors=dict(zip(err, torch.stack(list(err.values())).tolist())))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", type=int, default=list(range(48)))
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--keys", type=int, default=32768)
    p.add_argument("--tail", type=int, default=256)
    a = p.parse_args()
    rows = {}
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    for layer in a.layers:
        r = one(request(layer, a.keys, torch.bfloat16), a.count, a.keys, a.tail)
        rows[layer] = r
        print(
            layer,
            [
                round(100 * math.sqrt(r["errors"][x] / r["den"]), 4)
                for x in ("v", "group-256", "past-512", "past2-512", f"past2-{a.keys}")
            ],
            flush=True,
        )
    summary = {}
    den = sum(x["den"] for x in rows.values())
    for mode in r["errors"]:
        errs = [math.sqrt(x["errors"][mode] / x["den"]) for x in rows.values()]
        summary[mode] = [
            math.sqrt(sum(x["errors"][mode] for x in rows.values()) / den),
            max(errs),
            sum(x >= 0.01 for x in errs),
        ]
    Path("sharing.json").write_text(
        json.dumps(dict(args=vars(a), by_layer=rows, summary=summary), indent=2) + "\n"
    )
    for mode, u in summary.items():
        print(mode, *u)


if __name__ == "__main__":
    main()
