"""Matched two-die test. Wall path includes ordered weighted sum, traffic and restore."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json

import torch
import torch.distributed as dist

import micro as m
import seq_check as sc
import seq_path as sp
import seq_down as sd
import seq_down_test as dt
import seq_shard
import seq_wire as wire
from seg_tp import measure, allreduce
from tp_reference import power_grid


def reference(x, e, m, g):
    """Arithmetic-only reference. Use true binary grid; do not use device ldexp."""
    u = x.reshape(-1, g).float()
    peak = u.abs().amax(1, True)
    if e == 0:
        step = peak * (1.0 / 127.0)
        return (
            ((u / torch.where(step > 0, step, 1.0)).round().clamp(-127, 127) * step)
            .reshape_as(x)
            .bfloat16()
        )
    _, h = torch.frexp(peak)
    _, f = torch.frexp(u.abs())
    low = (h + 1 - (1 << e)).clamp_min(-119)
    grid = power_grid(u.device)
    unit = grid[(torch.maximum(f - 1, low) - m + 126).long()]
    limit = (2.0 - 2.0 ** (-m)) * grid[(low + (1 << e) - 2 + 126).long()]
    value = (u / unit).round() * unit
    return torch.minimum(limit, torch.maximum(-limit, value)).reshape_as(x).bfloat16()


def test(rank, ch, args):
    x = m.load(rank, ch)
    sp.mirror.clear()
    left, right = sp.buffers(x, 0, rank, dist.group.WORLD)
    assert torch.equal(left[-1], right[-1])
    y = sp.selected(x.codes, x.scales, x.ids, rank, left, right, late=True)
    gold = allreduce(m.reduce(x, sc.tensor(x, True)[2]))
    wt = x.weights.view(2, -1)[rank]
    truth = seq_shard.gather(dt.reference(y, wt))
    fp = sd.combine(y, wt, False)
    base = sd.combine(y, wt)
    # Distinguish the weighted sum from the codec. For all divergent values,
    # independently simulate both FP32 rounding sequences with host FP64 products.
    x1 = fp.chunk(2)[rank]
    x2 = truth.chunk(2)[rank]
    rr, cc = (x1 != x2).nonzero(as_tuple=True)
    values = y.view(4096, 8, 2048)[rr, :, cc].cpu().double()
    terms = values * wt.view(4096, 8)[rr].cpu().double()
    fma = terms[:, 0].float()
    sep = fma.clone()
    for j in range(1, 8):
        fma = (fma.double() + terms[:, j]).float()
        sep = sep + terms[:, j].float()
    witnesses = {
        label: {
            k: int((z.bfloat16() != arm[rr, cc].cpu()).sum())
            for k, z in {"separate": sep, "one_round": fma}.items()
        }
        for label, arm in {"op": x1, "addcmul": x2}.items()
    }
    delta = dt.discrepancy(fp, truth)
    assert delta["l2"] < 0.01 and (
        witnesses["op"]["one_round"] == 0 or witnesses["op"]["separate"] == 0
    ), (delta, witnesses)
    record = dict(
        layer=x.layer,
        chunk=ch,
        rank=rank,
        resource={},
        bytes={},
        control=dt.discrepancy(fp, gold),
        sum_l2=delta,
        divergences=len(rr),
        rounding=witnesses,
        tests={},
    )
    ops = {
        "base": partial(sd.combine, y, wt),
        "bf16": partial(sd.combine, y, wt, False),
    }
    for name in args.specs.split(","):
        spec = tuple(map(int, name.split("x")))
        record["bytes"][name] = wire.size(*spec)
        res = record["resource"][name] = {}
        v = wire.run(y, wt, spec, info=res)
        t = reference(truth, *spec)
        ref = dt.discrepancy(v, t)
        chk = dt.discrepancy(v, gold)
        exact_codec = dt.discrepancy(v, reference(fp, *spec))
        record["tests"][name] = dict(
            torch=ref, frozen=chk, plain=dt.discrepancy(v, fp), codec=exact_codec
        )
        assert exact_codec["l2"] < 0.01
        assert ref["l2"] < 0.01, (name, ref)
        if spec == (2, 7, 32):
            assert torch.equal(v.view(torch.int16), base.view(torch.int16))
        ops[name] = partial(wire.run, y, wt, spec)
    record["bench"] = measure(ops, args.repeats)
    print(
        "WIRE",
        rank,
        ch,
        {k: round(r["ms"], 4) for k, r in record["bench"].items()},
        flush=True,
    )
    return record


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/wire.init",
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=200),
    )
    try:
        rows = []
        for ch in map(int, args.chunks.split(",")):
            rows.append(test(rank, ch, args))
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument(
        "--specs",
        default="2x7x32,2x6x32,2x6x16,1x7x16,1x7x8,1x7x32,0x7x8,0x7x16,0x7x32,2x5x16,1x6x8",
    )
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
