"""Compare contracted INT8 expert GEMVs on genuine final-step or routed Prefill rows."""

import argparse
from pathlib import Path
import json
import torch
from types import SimpleNamespace
from portable.swiglu import swiglu_int8
from qwen3_int8 import t150_moe as tm
from ixformer.inference import functions as ixf
import micro as m
import decode_kernels as dk
import reference as ref


def original(xs):
    return tm.route_gemv(
        *xs, output_dtype=torch.bfloat16, broadcast_input=xs[1].size(2) == 2048
    )


def apply(xs, cfg):
    if cfg:
        return dk.apply(*xs, cfg)
    return original(xs)


def route(d, g, u):
    return (
        (d.codes, d.w13_weight, d.scales, d.w13_weight_scale, d.ids)
        if g
        else (u[0], d.w2_weight, u[1], d.w2_weight_scale, d.ids)
    )


def data(rank, use_prefill, count=4, scenario="real"):
    samples = []
    if not use_prefill:
        layers = torch.load(
            f"/fixtures/decode-r{rank}.pt", map_location="cpu", weights_only=True
        )
    for chunk in range(count):
        c = m.load(rank, chunk)
        d = SimpleNamespace(layer=c.layer, rank=rank)
        for key in ("codes", "scales", "ids", "weights", "x"):
            setattr(
                d,
                key,
                getattr(c, key)[:1].clone()
                if use_prefill
                else layers[c.layer][key].cuda(),
            )
        if not use_prefill:
            d.logits = layers[c.layer]["logits"].cuda()
            d.router_weight = layers[c.layer]["router_weight"].cuda()
        for key in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            setattr(d, key, getattr(c, key))
        if scenario == "zero":
            d.codes.zero_()
            d.scales.zero_()
        elif scenario == "extreme":
            d.codes[:, ::2] = 127
            d.codes[:, 1::2] = -127
            d.scales *= 32.0
        elif scenario == "tail":
            d.ids.copy_(torch.arange(120, 128, dtype=d.ids.dtype, device=d.ids.device))
        elif scenario != "real":
            raise ValueError(scenario)
        d.g = route(d, True, None)
        d.gate = original(d.g)
        d.h = swiglu_int8(d.gate)
        d.d = route(d, False, d.h)
        d.down = original(d.d)
        d.y = merge(d, d.down)
        samples.append(d)
    return samples


def merge(d, y):
    return ixf.moe_output_reduce_sum(
        input=y.view(1, 8, 2048), topk_weight=d.weights, scaling_factor=1.0
    )


def batch(batchdata, key, cfg):
    return [apply(getattr(d, key), cfg) for d in batchdata]


def sweep(key, extended, chain):
    if key == "d":
        base = [
            (4, 32, 1),
            (8, 32, 1),
            (16, 32, 1),
            (8, 32, 2),
            (16, 32, 2),
            (32, 32, 2),
            (16, 32, 4),
            (32, 32, 4),
            (8, 16, 1),
            (16, 16, 1),
            (32, 16, 2),
            (32, 16, 1),
            (4, 16, 1),
            (8, 16, 2),
            (16, 16, 2),
            (16, 8, 1),
            (8, 8, 1),
            (32, 8, 1),
            (64, 8, 2),
            (4, 8, 1),
            (16, 4, 1),
            (32, 4, 1),
        ]
    else:
        base = [
            (1, 512, 1),
            (2, 512, 1),
            (4, 512, 2),
            (8, 512, 4),
            (2, 256, 1),
            (4, 256, 2),
            (2, 128, 1),
            (4, 128, 1),
            (4, 128, 2),
            (8, 128, 2),
            (4, 64, 1),
            (8, 64, 2),
            (8, 64, 1),
            (1, 256, 1),
            (4, 256, 1),
            (8, 128, 1),
            (2, 64, 1),
            (8, 32, 1),
            (4, 32, 1),
            (16, 64, 1),
        ]
    for bn, words, w in base:
        for group in [1, 8, 32] if extended else [1]:
            if (2048 if key == "d" else 768) % (bn * group) == 0:
                yield (bn, words, w, chain, group)


def time_batch(cases, key, args):
    fns = {"frozen": lambda: batch(cases, key, None)}
    resources = {}
    for cfg in sweep(key, args.extended, args.chain):
        name = str(cfg)
        fns[name] = lambda cfg=cfg: batch(cases, key, cfg)
        ys = fns[name]()
        for d, y in zip(cases, ys):
            target = d.down if key == "d" else d.gate
            assert torch.equal(y, target), (cfg, d.layer, ref.compare(y, target))
        obj = dk.launch(*getattr(cases[0], key), ys[0], cfg)
        resources[name] = dict(
            regs=obj.n_regs, smem=obj.metadata.shared, spills=obj.n_spills
        )
    # Avoid exhausting virtual address reservations with >50 graph-private pools.
    t = {}
    names = list(fns)[1:]
    for start in range(0, len(names), 24):
        small = {
            "frozen": fns["frozen"],
            **{n: fns[n] for n in names[start : start + 24]},
        }
        ab = m.paired(small, args.repeats, inner=args.inner)
        t.update(ab)
        if start:
            t["frozen_batch" + str(start)] = ab["frozen"]
    us = {k: round(v["ms"] * 1000 / len(cases), 3) for k, v in t.items()}
    print(
        "RESULT",
        key,
        "base",
        us["frozen"],
        "fast",
        sorted(us.items(), key=lambda kv: kv[1])[:8],
    )
    return dict(
        us=us,
        replays_per_event=args.inner,
        cases_per_replay=len(cases),
        raw=t,
        resources=resources,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--repeats", type=int, default=31)
    p.add_argument("--inner", type=int, default=7)
    p.add_argument("--prefill", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--chain", action="store_true")
    p.add_argument("--keys", default="dg")
    args = p.parse_args()
    cases = data(args.rank, args.prefill)
    stats = dict(args=vars(args), layers=[c.layer for c in cases])
    for k in args.keys:
        stats[k] = time_batch(cases, k, args)
        Path("/reports/rows.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
