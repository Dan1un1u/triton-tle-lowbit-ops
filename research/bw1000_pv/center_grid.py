"""Compare causal V ranges on a token sample. This is not a timing or acceptance test."""

import argparse
import json
import math
from pathlib import Path

import torch
from fixtures import encode, request
from pv_ref import fast_weight
from survey import score_block


@torch.no_grad()
def sample(layer, n, count):
    raw = request(layer, n, torch.bfloat16)
    q, qs = encode(raw[0])
    k, ks = encode(raw[1])
    ktrim = ((ks.view(torch.int32) + 2) & -4).view(torch.float32)
    v, vs = encode(raw[2])
    vf = v.float() * vs[..., None]
    device = q.device
    token = torch.linspace(0, 8191, count, device=device).round().long()
    z = score_block(q, qs, k, ktrim, token)
    causal = n - 8192 + token.repeat_interleave(8)
    end = ((causal // 128) + 1) * 128
    col = torch.arange(n, device=device)[None, :]
    inner = (col >= 256) & (col < end[:, None] - 256)
    actual = torch.exp2(z - 16.0)
    weight = torch.where(inner, fast_weight(z, 2), actual)
    prob = weight / weight.sum(-1, keepdim=True)
    view = prob.view(4, count * 8, -1, 128)
    scale = view.amax(-1, keepdim=True).clamp_min(1.0e-34) / 127
    code = ((view / scale).round() * scale).view_as(prob)
    middle = torch.where(inner, prob, 0.0)
    code = torch.where(inner, code, 0.0)
    vals = vf.transpose(0, 1).contiguous()
    ref = torch.bmm(prob, vals)
    norm = ref.square().sum()
    # All expressions are differences from the same float PV and exclude
    # edge rounding. The whole-operator replay independently checks edges.
    m = middle.sum(-1, keepdim=True)
    dv = code.sum(-1, keepdim=True) - m
    ref_inner = torch.bmm(middle, vals)
    base = torch.bmm(code, vals) - ref_inner
    history = vf[256 : n - 8192]
    avg = history.mean(0)
    lo = history.amin(0)
    hi = history.amax(0)
    symmetric = torch.maximum(-lo, hi)
    centered = torch.maximum(hi - avg, avg - lo)
    union = torch.maximum(symmetric, centered)
    half = (hi - lo) * 0.5
    out = dict(keys=n, layer=layer, norm2=float(norm), results={})

    def compare(tag, bound, center, align=False):
        step = bound.clamp_min(1.0e-5) / 127
        if align:
            center = (center / step).round() * step
        dist = vals / step[:, None, :] - (center / step)[:, None, :]
        vq = dist.round().clamp(-127, 127) * step[:, None, :]
        err = torch.bmm(code, vq) + m * center[:, None, :] - ref_inner
        ppart = base - dv * center[:, None, :]
        vpart = err - ppart
        recent = dist[:, n - 8192 : n - 256].abs().view(4, -1, 4096)
        trigger = ((recent > 127.5).sum(-1) >= 64) | (recent.amax(-1) > 381.0)
        power = [float(x.square().sum() / norm) for x in (err, ppart, vpart)]
        out["results"][tag] = dict(
            l2=math.sqrt(power[0]),
            p=math.sqrt(power[1]),
            v=math.sqrt(power[2]),
            shift_heads=int(trigger.any(-1).sum()),
            ratio=float((step * 127 / union.clamp_min(1.0e-5)).mean()),
        )

    compare("union", union, avg)
    compare("aligned", union, avg, True)
    compare("symmetric", symmetric, torch.zeros_like(avg))
    compare("center", centered, avg)
    compare("mid", half, (hi + lo) * 0.5)
    for tag, r in (
        ("span25", half * 0.25 + union * 0.75),
        ("span50", half * 0.5 + union * 0.5),
        ("span75", half * 0.75 + union * 0.25),
        ("project", symmetric),
        ("tight", torch.minimum(centered, symmetric)),
    ):
        center = torch.minimum(torch.maximum(avg, hi - r), lo + r)
        compare(tag, r, center)
        compare(tag + "_aligned", r, center, True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=80)
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(48)))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    dest = Path("center-grid.json")
    data = dict(count=args.count, complete=False, tests=[])
    for layer in args.layers:
        for n in (16384, 24576, 32768):
            a = sample(layer, n, args.count)
            print(layer, n, "union", a["results"]["union"]["l2"], flush=True)
            data["tests"].append(a)
        dest.write_text(json.dumps(data, allow_nan=False) + "\n")
    data["complete"] = True
    dest.write_text(json.dumps(data, allow_nan=False) + "\n")
