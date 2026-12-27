"""Which grouping of the 128 exponentials preserves the vendor TopK results?"""

import argparse
import json
import torch
import triton
import triton.language as tl
from pathlib import Path
from ixformer.inference import functions as ixf


@triton.jit
def _values(S, Y, N: tl.constexpr):
    i = tl.program_id(0)
    a = tl.arange(0, 128)
    x = tl.load(S + i * 128 + a).to(tl.float32)
    x = x - tl.max(x, 0)
    if N == 0:
        y = tl.exp(x)
    else:
        y = tl.exp2(x * 1.4426950408889634)
    tl.store(Y + i * 128 + a, y)


def powers(x, i):
    if i in (0, 1):
        y = torch.empty_like(x, dtype=torch.float32)
        _values[(len(x),)](x, y, i, num_warps=1, enable_fp_fusion=False)
        return y
    x = x.float()
    center = x - x.amax(1, True)
    if i == 2:
        return torch.exp(center)
    if i == 3:
        return torch.exp2(center * 1.4426950408889634)
    return center.cpu().double().exp().float().cuda()


def add(a, k):
    if k == 2:
        return a.sum(-1)
    if k == 3:
        return a.float().double().sum(-1).float()
    if k == 0:
        out = a[..., 0]
        for x in a.unbind(-1)[1:]:
            out = out + x
        return out
    while a.shape[-1] > 1:
        if k == 1:
            b, c = a.chunk(2, -1)
        else:
            b, c = a[..., ::2], a[..., 1::2]
        a = b + c
    return a.squeeze(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int)
    a = p.parse_args()
    torch.manual_seed(439)
    full = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    x = torch.cat([d["logits"] for d in full]).cuda()
    n = 2048
    xr = (torch.randn(n, 128, device="cuda") * 2.3).bfloat16()
    xt = torch.randint(-4, 5, (256, 128), device="cuda").bfloat16()
    x = torch.cat([x, xr, xt, torch.zeros_like(x[:1])])
    w, ids = ixf.moe_topk_softmax(x.float(), 8, renormalize=False)
    order = torch.sort(x.float(), dim=1, descending=True, stable=True).indices[:, :8]
    report = dict(
        ids_diff=int((order != ids).sum()), ties=ids[-1].tolist(), rows=len(x)
    )
    print("CHECK", report)
    vals = []
    for i in range(5):
        v = powers(x, i)
        chosen = v.gather(1, ids.long())
        ratios = w[:, :1] * chosen
        print("CHECK", i, "exp mismatch", int((ratios != w).sum()))
        for group in (1, 2, 4, 8):
            for a1 in (0,) if group <= 2 else (0, 1, 4):
                for stride in (0,) if group == 1 else (0, 1):
                    grouped = (
                        v.reshape(len(v), -1, group)
                        if stride == 0
                        else v.reshape(len(v), group, -1).transpose(1, 2)
                    )
                    s = add(grouped, a1)
                    for a2 in (1, 2, 4):
                        denom = add(s, a2).unsqueeze(1)
                        for inverse in (True, False):
                            result = (
                                chosen * denom.reciprocal()
                                if inverse
                                else chosen / denom
                            )
                            ne = result != w
                            vals.append(
                                [
                                    int(ne.sum()),
                                    int(ne[:48].sum()),
                                    int(ne[:, 0].sum()),
                                    i,
                                    group,
                                    a1,
                                    stride,
                                    a2,
                                    inverse,
                                ]
                            )
    report["sweep"] = sorted(vals)
    print("RESULT", report["sweep"][:6])
    Path("/reports/rows.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
