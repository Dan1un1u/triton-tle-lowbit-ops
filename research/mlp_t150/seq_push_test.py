"""Fused P2P comparison against the exact E2M7/32 payload in the locked model."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json

import torch
import torch.distributed as dist

import micro as m
import seq_path as sp
import seq_down as sd
from peer_combine import Pair
from seq_push import run
from seg_tp import measure, diagnose


def test(c, rank, pair, args):
    sp.mirror.clear()
    a, b = sp.buffers(c, 0, rank, dist.group.WORLD)
    assert torch.equal(a[-1], b[-1])
    y = sp.selected(c.codes, c.scales, c.ids, rank, a, b, late=True)
    w = c.weights.view(2, -1)[rank]
    ref = sd.combine(y, w)
    ops = {"gather": partial(sd.combine, y, w)}
    modes = ("direct", "high", "exp") if args.headers else ("direct", "dual", "pull")
    for mode in modes:
        for size, warps in (
            (512, 4),
            (1024, 4),
            (1024, 8),
            (2048, 8),
            (2048, 4),
            (2048, 16),
        ):
            ops[f"{mode}_{size}_{warps}"] = partial(run, pair, y, w, mode, size, warps)

    def verify():
        for name, op in ops.items():
            result = op()
            assert torch.equal(result.view(torch.int16), ref.view(torch.int16)), (
                name,
                rank,
            )

    verify()
    changing = 18
    for k in range(changing):
        a = w * ((k + 1.0) * (1 if (rank + k // 2) % 2 else -1))
        if k % 2 == rank:
            for _ in range(3):
                a = a.clone()
        z = run(pair, y, a, modes[k % 3])
        if k % 3 == 2:
            torch.cuda.synchronize()
        expected = sd.combine(y, a)
        assert torch.equal(z.view(torch.int16), expected.view(torch.int16)), (k, rank)
    timings = measure(ops, args.repeats)
    verify()
    row = dict(
        rank=rank, layer=c.layer, chunk=c.chunk, changing=changing, bench=timings
    )
    if args.trace:
        row["trace"] = {
            n: diagnose(rank, ops[n], n)
            for n in ("gather", *[key + "_2048_8" for key in modes])
        }
    print(
        "COMM",
        rank,
        c.layer,
        {k: round(v["ms"], 4) for k, v in timings.items()},
        flush=True,
    )
    return row


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/combine.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, args.chunks.split(",")):
            rows.append(test(m.load(rank, ch), rank, pair, args))
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument("--headers", action="store_true")
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
