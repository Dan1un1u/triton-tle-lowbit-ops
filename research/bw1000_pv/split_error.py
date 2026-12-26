"""Attribute PV errors on real attention inputs, without reading task answers."""

import argparse
import json
import math
from pathlib import Path

import torch
from fixtures import encode, request
from survey import score_block


@torch.no_grad()
def run(layer, n, count):
    raw = request(layer, n, torch.bfloat16)
    dev = raw[0].device
    q, qs = encode(raw[0])
    k, ks = encode(raw[1])
    v, vs = encode(raw[2])
    vf = v.float() * vs[..., None]
    token = torch.linspace(0, 8191, count, device=dev).round().long()
    z = score_block(q, qs, k, ks, token)
    p = torch.exp2(z - z.amax(-1, keepdim=True))
    p /= p.sum(-1, keepdim=True)
    baseline = torch.bmm(p, vf.transpose(0, 1))
    norm = baseline.square().sum()
    col = torch.arange(n, device=dev)
    end = ((n - 8192 + token.repeat_interleave(8)[:, None]) // 128 + 1) * 128
    hist = vf[256:8192]
    center = hist.mean(0)
    absmax = hist.abs().amax(0).clamp_min_(1e-5)
    peak = (hist - center).abs().amax(0).clamp_min_(1e-5)
    span = (hist.amax(0) - hist.amin(0)).clamp_min_(1e-5) * 0.5
    mid = (hist.amax(0) + hist.amin(0)) * 0.5
    result = {"layer": layer, "keys": n, "reference2": float(norm), "l2": {}}

    def save(name, out):
        result["l2"][name] = math.sqrt(float((out - baseline).square().sum() / norm))

    def view(center, limit, correct=False):
        scale = limit / 127.0
        raw = (vf - center) / scale
        residual = raw.round().clamp_(-127, 127) * scale
        if correct:
            delta = (vf - center - residual)[256:8192].mean(0)
            residual = residual + delta
        return residual

    def prob(width, levels):
        t = p.view(4, count * 8, -1, width)
        step = t.amax(-1, keepdim=True).clamp_min_(1e-29) / levels
        return (step * (t / step).round()).view_as(p)

    def mat(m, v):
        return torch.bmm(m.contiguous(), v.transpose(0, 1))

    round128 = prob(128, 127)

    def split(tail):
        edge = (col < 256) | (col >= end - tail)
        return torch.where(edge, 0.0, p), torch.where(edge, 0.0, round128), torch.where(edge, p, 0.0)

    inner, codes, edge = split(256)
    base = mat(edge, vf)
    result["mean_interior_mass"] = float(inner.sum(-1).mean())
    result["rounded_mass_abs"] = float((codes - inner).sum(-1).abs().mean())
    u = inner.sum(-1, keepdim=True)
    vf0 = vf - center
    residual = view(center, absmax)
    save("V_only", base + mat(inner, residual + center))
    save("P_only", base + mat(codes, vf0) + u * center[:, None, :])
    clipped = vf0.clamp(-absmax, absmax)
    save("V_clip_only", base + mat(inner, clipped + center))
    save("V_round_only", base + mat(inner, (vf0 * 127 / absmax).round() * absmax / 127 + center))
    result["v_clipped"] = float((vf0.abs() > absmax).float().mean())
    result["clipped_attention_mass"] = float(mat(inner, (vf0.abs() > absmax).float()).mean())
    for width in (32, 64, 128):
        for levels in (127, 255):
            tmp = torch.where(inner > 0, prob(width, levels), 0.0)
            save(f"w{width}p{levels}", base + mat(tmp, residual) + u * center[:, None, :])
    del tmp
    for mode, origin, limit in [
        ("zero", torch.zeros_like(center), absmax),
        ("mean", center, absmax),
        ("center_abs", center, peak),
        ("mid", mid, span),
        *((f"mean_{scale}", center, absmax * scale) for scale in (0.80, 0.9, 1.125, 1.25, 1.5, 2.0)),
    ]:
        for correct in (False, True):
            est = view(origin, limit, correct)
            save(mode + ("_bias" if correct else ""), base + mat(codes, est) + u * origin[:, None, :])
    for tail in (512, 1024, 2048):
        a, b, c = split(tail)
        save(
            "tail" + str(tail), mat(c, vf) + mat(b, residual) + a.sum(-1, keepdim=True) * center[:, None, :]
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=[0])
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    data = dict(per_head=args.count, tests=[])
    for layer in args.layers:
        for n in (16384, 24576, 32768):
            item = run(layer, n, args.count)
            data["tests"].append(item)
            e = item["l2"]
            print(
                layer,
                n,
                *[
                    round(e[k] * 100, 4)
                    for k in ["P_only", "V_only", "V_clip_only", "w128p127", "w128p255"]
                ],
                flush=True,
            )
        Path("split.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
