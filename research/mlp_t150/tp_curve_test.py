"""Probe eight-bit transmission independently of the frozen expert projections."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json
import torch
import torch.distributed as dist
import micro as m
import tp_concurrent as orig
import tp_curve as sp
from tp_modes import COLUMN_EXP, COLUMNS, column_words
import curve_reference as ref
from tp_reference import float_reference
from tp_concurrent_test import prepare
from seg_tp import diagnose, measure
from peer_combine import Pair


def across(x):
    z = x.float().clone()
    dist.all_reduce(z)
    return z.bfloat16()


def error(x, y):
    diff = (x.float() - y.float()).norm(dim=-1)
    base = y.float().norm(dim=-1)
    row = diff / base.clamp(min=1e-28)
    return dict(
        l2=float((diff.norm() / base.norm().clamp(min=1e-28)).item()),
        max_token=float(row.max().item()),
        p99=float(row.cpu().kthvalue(8111).values.item()),
        mismatch=int((x != y).sum()),
    )


def trial(pair, c, a):
    x, w, raw, _ = prepare(c)
    rounded = ref.partial(raw, w)
    quality = any(k in COLUMNS for k in a.specs.split(","))
    if quality:
        # BF16 x FP32 multiplication and the addition round jointly in CoreX
        # machine code. Keep the separate-rounding comparison observable.
        from sum_contract import host_sums

        v = raw.reshape(8192, 8, 2048)
        local = torch.cat(
            [
                host_sums(t, p)["fused"]
                for t, p in zip(v.split(256), w.reshape(8192, 8).split(256))
            ]
        ).to(w.device)
    else:
        local = rounded
    baseline = across(local)
    assert torch.isfinite(local).all() and local.float().abs().max() < 1e27
    ops = {"cols3": partial(orig.run, pair, x, w, (768, 512, 256, 64))}
    want = {"cols3": across(float_reference(local, 2, 32))}
    for k in a.specs.split(","):
        if k in COLUMNS:
            bits = COLUMN_EXP[k]
            ops[k] = partial(orig.run, pair, x, w, COLUMNS[k], bits=bits)
            want[k] = (
                baseline
                if bits == 8 or bits < 0
                else across(float_reference(local, bits, 32))
            )
            continue
        cfg = tuple(map(int, k.split("_")))
        if len(cfg) == 3:
            cfg = (*cfg, 256, 64)
        ops[k] = partial(sp.run, pair, x, w, cfg)
        want[k] = across(ref.restore(local, *cfg[:3]))
    accuracy = {}
    resources = {}
    for name, fn in ops.items():
        y, tmp = fn(retain=True, info=resources.setdefault(name, {}))
        assert torch.equal(tmp.view(torch.int16), raw.view(torch.int16)), name
        got = error(y, want[name])
        drift = error(y, baseline)
        assert float(got["l2"]) < 0.01, (name, got)
        if quality and name in COLUMNS:
            assert got["mismatch"] == 0, (name, got)
        assert torch.equal(y, across(y) / 2), name
        accuracy[name] = dict(implementation=got, algorithm=drift)
    bench = measure(ops, a.repeats)
    for name, fn in ops.items():
        assert error(fn(), want[name]) == accuracy[name]["implementation"], name
    escapes = {}
    for name in ops:
        e = COLUMN_EXP.get(name, 0)
        if e < 0:
            exps = (local.view(torch.int16).to(torch.int32).reshape(-1, 32) >> 7) & 255
            mask = exps.amax(1, keepdim=True) - exps >= ((1 << (-e)) - 1)
            escapes[name] = dict(
                values=int(mask.sum()),
                groups=int(mask.any(1).sum()),
                bytes_sent=column_words(-e) * 2 + int(mask.sum()),
                reserved_bytes=column_words(e) * 4,
            )
    out = dict(
        escapes=escapes,
        rank=pair.rank,
        chunk=c.chunk,
        scenario=c.scenario,
        layer=c.layer,
        bench=bench,
        accuracy=accuracy,
        fma_reference=quality,
        separate_vs_fused_local=error(rounded, local),
        resources=resources,
    )
    if a.trace:
        out["trace"] = {key: diagnose(pair.rank, fn, key) for key, fn in ops.items()}
    print(
        "CURVE",
        pair.rank,
        c.chunk,
        c.scenario,
        [
            (k, round(v["ms"], 4), round(accuracy[k]["algorithm"]["l2"] * 100, 4))
            for k, v in bench.items()
        ],
        flush=True,
    )
    return out


def main(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/tp_curve.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        words = max(
            [8192 * 2048]
            + [column_words(COLUMN_EXP[k]) for k in a.specs.split(",") if k in COLUMNS]
        )
        pair = Pair(words=words)
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for sc in a.scenarios.split(","):
                rows.append(trial(pair, m.load(rank, ch, sc), a))
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument(
        "--specs", default="8_127_1,16_127_1,32_127_1,16_95_2,32_95_2,16_111_4"
    )
    p.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
