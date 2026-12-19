"""Untimed counterfactuals on the same Q/K/V. Full 32K tail, FP32 accumulator.

All paths share scores, unrounded denominator, input codes, output format and
causal mask. The matrix operands differ. Per-page FP16 controls normalize
weights by page mass before casting, so the FP16 exponent range is sufficient.
"""

import json
import math
import sys

import torch
from screen import ROOT


@torch.inference_mode()
def measure(rank, layer):
    n = 32768
    d = torch.load(
        ROOT / f"pv-{n}-{rank}-{layer:02d}.pt", map_location="cpu", weights_only=True
    )
    assert (d["rank"], d["layer"], d["context"]) == (rank, layer, n)
    q, k, v, qs, ks, vs = [
        d[key].cuda().float() for key in ("full_q", "k", "v", "full_qs", "ks", "vs")
    ]
    suffix = 2 if layer < 42 else 16
    total = {}

    def add(name, y, ref):
        before = (y - ref).square().sum()
        after = (y.bfloat16().float() - ref).square().sum()
        total[name] = total.get(name, 0) + torch.stack((before, after))

    norm = 0
    col = torch.arange(128, device="cuda")
    phase = ((col * 5) % 16) * 16 + 8
    for h in range(2):
        qry = q[h].reshape(-1, 128)
        qscale = qs[h].reshape(-1, 1) * (d["scale"] * math.log2(math.e))
        keys = k[:, h].reshape(-1, 128)
        sk = ks[:, h].reshape(-1)
        val8 = v[:, h].transpose(-1, -2).contiguous()
        sv = vs[:, h].reshape(-1)
        val = val8.flatten(0, 1) * sv[:, None]
        bf = val.bfloat16().float()
        vh = val.half().float().unflatten(0, (-1, 128))
        bias = ((phase.float() - 128) @ val8 / 1024).round()[:, None, :]
        for t in range(128):
            first = n - 8192 + t * 64
            end = first // 128 + 1
            r = slice(t * 512, (t + 1) * 512)
            b = end * 128
            a = qry[r] @ keys[:b].T
            scores = a * (qscale[r] * sk[None, :b])
            mask = first % 128 + torch.arange(512, device="cuda") // 8
            scores[:, -128:].masked_fill_(col[None, :] > mask[:, None], -torch.inf)
            w = scores.exp2()
            den = w.sum(-1, keepdim=True)
            ref = (w @ val[:b]) / den
            norm += ref.square().sum()
            add("output_only", ref, ref)
            wb = w.bfloat16().float()
            add("bf16_p", (wb @ val[:b]) / den, ref)
            add("bf16_v", (w @ bf[:b]) / den, ref)
            add("bf16_both", (wb @ bf[:b]) / den, ref)
            pages = w.unflatten(-1, (-1, 128))
            unit = pages.sum(-1, keepdim=True).clamp_min(1e-30) / 1024
            half = (pages / unit).half().float().transpose(0, 1)
            perpage = torch.bmm(half, vh[:end]) * unit.transpose(0, 1)
            add("fp16_pages", perpage.sum(0) / den, ref)
            edge = perpage[:2].sum(0) + perpage[-suffix:].sum(0)
            interior = slice(2, end - suffix)
            vals = val8[interior]
            span = slice(256, b - suffix * 128)
            add("edge_only", (edge + w[:, span] @ val[span]) / den, ref)
            add("edge_bf16", (edge + wb[:, span] @ bf[span]) / den, ref)
            z = (w[:, span] * sv[None, span]).unflatten(-1, (-1, 128))
            peak = z.amax(-1, keepdim=True).clamp_min(1e-30)
            step = peak.transpose(0, 1) / 255

            def recover(dot, edge=edge, step=step, den=den):
                return (edge + (dot * step).sum(0)) / den

            nearest = (z * (255.0 / peak)).round().clamp_(0, 255)
            add("nearest", recover(torch.bmm(nearest.transpose(0, 1), vals)), ref)
            code = (
                (((z * (65280.0 / peak) + phase).round()) / 256.0)
                .floor()
                .clamp_(0, 255)
            )
            dots = torch.bmm(code.transpose(0, 1), vals)
            add("shifted", recover(dots), ref)
            add("compensated", recover(dots - bias[interior]), ref)
    print(
        json.dumps(
            {
                "n": n,
                "l": layer,
                "r": rank,
                "norm": float(norm),
                "suffix": suffix,
                "sse": {key: val.tolist() for key, val in total.items()},
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    where = list(range(48)) if len(sys.argv) == 1 else [int(x) for x in sys.argv[1:]]
    for layer in where:
        for rank in range(2):
            measure(rank, layer)
