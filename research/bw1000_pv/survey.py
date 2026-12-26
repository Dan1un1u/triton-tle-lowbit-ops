"""Cost-free offline diagnostics on the frozen QK score and V distributions.

Only looks at calibration inputs. Never use a task answer to choose layers.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from fixtures import encode, request


def score_block(q, qs, k, ks, idx):
    """Return base-two logits [4, 8*sample_tokens, L]. Integer dots are exact in FP32."""
    n = k.shape[0]
    rows = q.index_select(0, idx).view(-1, 4, 8, 128).transpose(0, 1).reshape(4, -1, 128)
    sq = qs.index_select(0, idx).view(-1, 4, 8).transpose(0, 1).reshape(4, -1, 1)
    d = torch.bmm(rows.float(), k.float().permute(1, 2, 0))
    z = (d * ks.T[:, None, :]) * (sq * (math.log2(math.e) / math.sqrt(128)))
    causal = idx.repeat_interleave(8) + n - 8192
    return z.masked_fill_(torch.arange(n, device=q.device)[None, :] > causal[:, None], -torch.inf)


def estimate(qraw, kraw, vraw, count):
    klen, device = len(kraw), qraw.device
    ids = torch.linspace(0, 8191, count, device=device).round().long()
    q, qs = encode(qraw)
    k, ks = encode(kraw)
    v, vs = encode(vraw)
    vf = v.float() * vs[..., None]
    z = score_block(q, qs, k, ks, ids)
    row_peak = z.amax(-1, keepdim=True)
    p = torch.exp2(z - row_peak)
    mass = p.sum(-1, keepdim=True)
    vhist = vf[256:8192]
    scale = vhist.abs().amax(0).clamp_min_(1e-5) * (1 / 127.0)
    center = vhist.mean(0) / scale
    residual = vf / scale - center
    dots = vraw.float().transpose(0, 1)
    floating = torch.bmm(p, vf.transpose(0, 1)) / mass
    orig = torch.bmm(p, dots) / mass
    ref_l2 = floating.square().sum()
    nzero = (residual.abs() > 127.5).float().mean()
    data = {
        "den": float(ref_l2),
        "vs_proj": float((orig - floating).square().sum()),
        "peak_min": float(row_peak.amin()),
        "peak_max": float(row_peak.amax()),
        "mass_max_log2": float((mass.log2() + row_peak).amax()),
        "v_saturated": float(nzero),
        "per_window": {},
    }
    # Offline upper bound for a layer held on the frozen path. No timing here.
    cols = torch.arange(klen, device=device)
    qpos = ids.repeat_interleave(8)[:, None] + klen - 8192
    for width in (32, 128, 512, klen):
        wg = p.view(4, count * 8, -1, width)
        step = wg.amax(-1, keepdim=True).clamp_min_(1e-30) * (1 / 127.0)
        rounded = ((wg / step).round() * step).view_as(p)
        plans = (0, 256, 1024, 2048) if width in (32, 128) else (256,)
        for tail in plans:
            protect = ((cols < 256) | (cols >= ((qpos // 128) + 1) * 128 - tail)) if tail else (cols < 0)
            inner = torch.where(protect, 0.0, rounded)
            edge = torch.where(protect, p, 0.0)
            numer = torch.bmm(inner, residual.round().clamp_(-127, 127).transpose(0, 1))
            numer += torch.bmm(edge, residual.transpose(0, 1))
            est = (numer / mass + center[None].transpose(0, 1)) * scale[None].transpose(0, 1)
            sse = float((est - floating).square().sum())
            data["per_window"][f"{width}-{tail}"] = {
                "error2": sse,
                "l2": math.sqrt(sse / data["den"]),
                "max_abs": float((est - floating).abs().amax()),
            }
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--layers", type=int, nargs="+", default=list(range(48)))
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    out = {"count_per_head": a.count, "scores": {}}
    for l in a.layers:
        for n in (16384, 24576, 32768):
            row = estimate(*request(l, n, torch.bfloat16), a.count)
            out["scores"][f"{l}-{n}"] = row
            print(
                l,
                n,
                round(row["peak_max"], 1),
                *(round(row["per_window"][f"128-{t}"]["l2"], 5) for t in (0, 256, 1024, 2048)),
                flush=True,
            )
        Path("survey.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
