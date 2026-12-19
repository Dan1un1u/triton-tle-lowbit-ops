"""Localize rare head-level drift on a private replay. CPU, untimed.

No generation, fitting or calibration on downstream labels. Head IDs are
selected from the original replay, not from the evaluation tasks.
"""

import argparse
import json
from pathlib import Path

import torch

from contract import affine_input, score_reference
from screen_pages import load


def patterns():
    lane = torch.arange(128)
    std = lane * 5 % 16
    yield "linear", std
    yield "ramp", lane % 16
    # Each group of 16 lanes contains every stratum exactly once.
    yield "reverse", sum(((lane >> j) & 1) << (3 - j) for j in range(4))
    yield "rotate", (std + (lane // 16) * 7) % 16
    yield "mirror", torch.where((lane // 16) % 2 == 0, std, 15 - std)
    yield "pairs", torch.where(lane % 2 == 0, (lane // 2) % 8, 15 - (lane // 2) % 8)
    yield "zones", (lane // 8) % 16
    rng = torch.Generator().manual_seed(123)
    yield "shuffled", torch.cat([torch.randperm(16, generator=rng) for _ in range(8)])


@torch.inference_mode()
def study(root, rank, layer, ctx, h, count):
    rows = load(root / f"pv-r{rank}/rows-{layer}-{ctx}.pt")
    cache = load(root / f"pv-r{rank}/cache-{layer}.pt")
    g = h // 8
    wide = ctx == 16384

    def flat(k):
        return cache[k][: ctx // 512, g].permute(0, 2, 1, 3).reshape(ctx, 128).float()

    k, v, sv = flat("k"), flat("v"), cache["sv"][g].float()
    indices = torch.linspace(0, 8191, count).round().long()
    keys = torch.arange(ctx)
    part = v.view(-1, 512, 128)
    err, energy = {}, 0.0
    for ix in indices.split(96):
        qs = rows["qs"][ix, h, None].float()
        q = rows["qc"][ix, h].float()
        truth = rows["bf"][ix, h].float()
        energy += float(truth.square().sum())
        dot = q @ k.T
        x = score_reference(dot, qs, wide)
        pos = ctx - 8192 + ix[:, None]
        visible = keys[None, :] <= pos
        x.masked_fill_(~visible, -torch.inf)
        p = x.softmax(dim=-1)

        def measure(name, y, truth=truth):
            err[name] = err.get(name, 0.0) + float(
                (truth - y.bfloat16().float()).square().sum()
            )

        measure("p_bf16_v", p @ (v * sv).bfloat16().float())
        measure("p_exact_v", (p @ v) * sv)
        z = x.view(len(ix), -1, 512).half()
        page = torch.arange(ctx // 512)
        edge = (page == 0) | (page >= pos // 512)
        mx = z.amax(-1, True).clamp_min(-80)
        scored = torch.where(
            edge[..., None], z.float(), affine_input(dot, qs, wide).reshape_as(z)
        )
        e = (scored - (mx - 5.53125).float()).half().float().exp().half()
        gain = mx.float().exp()
        chunks = e.reshape(len(ix), -1, 4, 128)
        sums = (chunks[:, :, 0] + chunks[:, :, 1]) + (chunks[:, :, 2] + chunks[:, :, 3])
        mass = ((sums.float().sum(-1) * 0.5).half().float() * 2 * gain.squeeze(-1)).sum(
            1, True
        )
        assert ((e.float() * gain).sum((1, 2)) > 0).all()

        def finish(name, w, part=part, gain=gain, mass=mass, measure=measure):
            numer = torch.bmm(w.transpose(0, 1).contiguous(), part).transpose(0, 1)
            total = ((numer / 512).half().float() * gain).sum(1)
            measure(name, total * (sv * (512 / 127)) / (mass / 127))

        finish("fp16_pages", e.float())
        for name, pattern in patterns():
            phi = (pattern.repeat(4) / 16 - 128).half()
            codes = (e + phi).floor().float().clamp(-128.0, 127.0) + 128
            finish(name, torch.where(edge[..., None], e.float(), codes))
    return {
        "rank": rank,
        "layer": layer,
        "ctx": ctx,
        "head": h,
        "rows": count,
        "energy": energy,
        "pct": {k: 100 * (v / energy) ** 0.5 for k, v in err.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panels", type=Path, nargs="+")
    cli.add_argument("--rows", type=int, default=256)
    cli.add_argument("--threshold", type=float, default=0.009)
    cli.add_argument("--root", type=Path, default=Path("/data"))
    cli.add_argument("--out", type=Path, default=Path("/out/heads.json"))
    args = cli.parse_args()
    results = []
    for path in args.panels:
        report = json.loads(path.read_bytes())
        for row in report["records"]:
            for h, l2 in enumerate(row["metrics"]["pv8"]["heads"]):
                if l2 < args.threshold:
                    continue
                rec = study(
                    args.root, row["rank"], row["layer"], row["context"], h, args.rows
                )
                rec["npu_pct"] = 100 * l2
                print(
                    len(results),
                    row["context"],
                    row["layer"],
                    h,
                    l2,
                    rec["pct"]["linear"],
                    flush=True,
                )
                results.append(rec)
    args.out.write_text(json.dumps(results, sort_keys=True))
