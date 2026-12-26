"""Pre-screen exponent errors on calibration data only. Not the full L2 test."""

import argparse
import json
from pathlib import Path

import torch
from fixtures import encode, request
from survey import score_block

MODES = ("exact", "quad", "linear", "bits", "bits2", "bits3")


def exp_weight(z, mode):
    """Base-two logits without bias; masked entries are handled by the caller."""
    if mode == "exact":
        return torch.exp2(z - 16.0)
    if mode in ("linear", "quad"):
        t = (z - 16.0).clamp(-120, 120)
        k = t.round()
        f = t - k
        if mode == "linear":
            p = 1.029030 + 0.68602000 * f
        else:
            p = 1.00044314 + (0.703448006 + 0.238428936 * f) * f
        return torch.ldexp(p, k.to(torch.int32))
    b = 126.9424673 - 16 if mode == "bits" else 111.0
    t = (z + b).clamp(0.0, 256.0)
    raw = t * (2147483520.0 / 256.0)
    if mode != "bits":
        f = t - t.floor()
        correction = 0.33976813 if mode == "bits2" else 0.30449799 + 0.07822817 * f
        raw = raw + ((f * f - f) * correction) * 8388608.0
    return raw.to(torch.int32).view(torch.float32)


def diff(y, ref):
    return float(torch.linalg.vector_norm(y - ref) / torch.linalg.vector_norm(ref))


@torch.no_grad()
def evaluate(layer, n, count):
    q0, k0, v0 = request(layer, n, torch.bfloat16)
    q, qs = encode(q0)
    k, ks = encode(k0)
    v, vs = encode(v0)
    vf = v.float() * vs[..., None]
    hist = vf[256:8192]
    s = hist.abs().amax(0).clamp_min_(1e-5) * (1.0 / 127)
    center = hist.mean(0) / s
    data = (vf / s - center).transpose(0, 1).contiguous()
    vq = data.round().clamp_(-127, 127)
    gen = torch.Generator(device="cpu").manual_seed(1674 + n + layer)
    idx = torch.randperm(8192, generator=gen)[:count].sort().values.to(q.device)
    true = score_block(q, qs, k, ks, idx)
    score = score_block(q, qs, k, ((ks.view(torch.int32) + 2) & -4).view(torch.float32), idx)
    weights = torch.exp2(true - 16.0)
    base = torch.bmm(weights, vf.transpose(0, 1)) / weights.sum(-1, keepdim=True)
    edge = exp_weight(score, "exact")
    goal = idx.repeat_interleave(8) + n - 8192
    keys = torch.arange(n, device=q.device)[None, :]
    guard = (keys < 256) | (keys >= ((goal[:, None] // 128 + 1) * 128 - 256))
    prefix = torch.bmm(torch.where(guard, edge, 0.0), data)
    r = dict(keys=n, layer=layer, tests={})
    for mode in MODES:
        p = torch.where(guard, edge, exp_weight(score, mode))
        denom = p.sum(-1, keepdim=True)
        full = torch.bmm(p, vf.transpose(0, 1)) / denom
        w = torch.where(guard, 0.0, p).reshape(4, count * 8, -1, 128)
        a = w.amax(-1, keepdim=True).clamp_min_(1e-28)
        pg = ((w * (127.0 / a)).round() * (a / 127.0)).reshape_as(p)
        vnum = torch.bmm(pg, vq) + prefix
        y = (vnum / denom + center[:, None, :]) * s[:, None, :]
        r["tests"][mode] = dict(algorithm=diff(y, base), score=diff(full, base), pv=diff(y, full))
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=128)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    data = dict(rows=[], count=args.count, synthetic_trajectory=True)
    for n in (16384, 24576, 32768):
        for layer in range(48):
            data["rows"].append(evaluate(layer, n, args.count))
            if layer % 8 == 7:
                print(n, layer, flush=True)
                Path("exp_grid.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
