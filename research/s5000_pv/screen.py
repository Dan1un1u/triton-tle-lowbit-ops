"""Numerical screening only. Real post-quantization S5000 inputs, sampled rows.

The INT8 online estimate omits rounding of the history numerator following an
anchor change. Final verification must include that step if a candidate uses it.
"""
from pathlib import Path
import argparse
import json
import math

import torch


def numbered(h, name, kv):
    return h[name][:, :, kv].reshape(-1, 128).float()


def relative(err, norm):
    return math.sqrt(err/max(1.e-30, norm))


def configure(value, start=256):
    prefix = value[start:8192]
    step = prefix.abs().amax(0).clamp(min=1.e-5) / 127.
    center = prefix.mean(0)
    return step, center


def to_fp(t, e=4):
    hi, dtype = (448, torch.float8_e4m3fn) if e == 4 else (57344, torch.float8_e5m2)
    return t.clamp(-hi, hi).to(dtype).float()


@torch.inference_mode()
def screen(h, rows, protect):
    ctx = h["context"]
    i = torch.arange(ctx)
    positions = rows.repeat_interleave(8)
    valid = i[None, :] <= (ctx - 8192 + positions)[:, None]
    end = (ctx - 8192 + positions // 480 * 480) // 64 * 64
    active = (i[None, :] < end[:, None] - protect[1]) & (i[None, :] >= protect[0])
    errs = {}
    norm = 0.
    stats = []
    for kv in range(4):
        sl = slice(8*kv, 8*kv+8)
        q = h["q"][rows, sl].reshape(-1, 128).float()
        qs = h["q_scale"][rows, sl].reshape(-1, 1)
        k = numbered(h, "k", kv)
        ks = h["k_scale"][:, :, kv].reshape(1, ctx)
        sv = h["v_scale"][:, :, kv].reshape(ctx, 1)
        v = numbered(h, "v", kv) * sv
        v0 = v.half().float()
        s = q @ k.T * (ks * (h["softmax_scale"] * math.log2(math.e))) * qs
        s.masked_fill_(~valid, -torch.inf)
        maximum = s.amax(1, keepdim=True)
        p = torch.exp2(s - maximum)
        den = p.sum(1, keepdim=True)
        y = p @ v0 / den
        norm += float(y.square().sum())
        p.masked_fill_(~active, 0)
        part0 = p @ v0
        def record(key, num):
            e = float(((num-part0)/den).square().sum())
            errs[key] = errs.get(key, 0.) + e
        step, center = configure(v)
        vr = (v-center)/step
        iv = vr.round().clamp(-127, 127)
        centered = iv * step
        fp = to_fp(vr*2)/2 * step
        bias = p.sum(1, keepdim=True)*center
        record("i8_v", p@centered+bias)
        record("e4_v", p@fp+bias)
        s.masked_fill_(~active, -torch.inf)
        m = s.view(len(q), -1, 64).amax(2)
        running = torch.cummax(m, dim=1)[0]
        interior = m.amax(1)
        stats.append(torch.stack((maximum.flatten(), interior, (part0/den).norm(dim=1),
                                  p.sum(1)/den.flatten()), dim=1))
        for key, anchor in (("page", m), ("online", running)):
            a = anchor.repeat_interleave(64, dim=1)
            a.masked_fill_(~active, 0)
            exp = torch.exp2(s-a)
            factor = torch.exp2(a-maximum).masked_fill_(~active,0)
            w8 = (exp*127).round().clamp(0, 127)*factor*(1./127.)
            record(key + "_i8", w8@centered+bias)
            record(key + "_i8_p", w8@v0)
            if key == "page":
                continue
            w4 = to_fp(exp*256)*factor*(1./256.)
            w5 = to_fp(exp*32768, 5)*factor*(1./32768.)
            record("online_e4_p", w4@v0)
            record("online_e4", w4@fp+bias)
            record("online_e5_e4", w5@fp+bias)
            record("online_e4_i8v", w4@centered+bias)
            record("online_e4_renorm", (w4@fp+bias) * p.sum(1, keepdim=True) /
                   w4.sum(1, keepdim=True).clamp(min=1.e-20))
    qs = torch.quantile(torch.cat(stats), torch.tensor([0., .01, .5, .99, 1.]), dim=0)
    return dict(layer=h["layer_index"], context=ctx, protected_tokens=protect, rows=rows.tolist(),
                l2={k:relative(e,norm) for k,e in errs.items()}, norm=norm,
                quantiles_max_interior_norm_share=qs.tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--fixtures", type=Path, default=Path("/fixtures"))
    args = p.parse_args()
    torch.set_num_threads(6)
    rows = torch.linspace(0,8191,args.count).round().long()
    result = []
    for layer in (47, 23, 0):
        h = torch.load(args.fixtures/f"prefill-kv32768-layer{layer}.pt", map_location="cpu", weights_only=True)
        assert torch.equal(h["table"][0,:512], h["page_ids"])
        for protect in ((0,0), (256,256), (256,2048)):
            r = screen(h, rows, protect)
            result.append(r)
            args.out.write_text(json.dumps(result, indent=2))
            print(layer, protect, {k:round(v*100,3) for k,v in r["l2"].items()}, flush=True)


if __name__ == "__main__":
    main()
