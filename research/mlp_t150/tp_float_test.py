"""Closed-loop physical TP test. The tail and normal ranges share one contract."""

from functools import partial
from datetime import timedelta
import json
from pathlib import Path
import torch
import torch.distributed as dist
import micro as m
from seg_tp import measure, allreduce, diagnose
import tp_codec as tc
import tp_precision as mp
import tp_float as fp
from tp_reference import float_reference
from tp_codec_test import assess


def worker(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/pair.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=150),
    )
    rows = []
    try:

        def transfer(x):
            return allreduce(x.clone())

        tc.check_bytes(rank, torch.device("cuda", rank), transfer)
        for k in a.chunks.split(","):
            c = m.setup(m.prepare(m.load(rank, int(k))))

            def base():
                return allreduce(m.reduce(c, c.y))

            expected = base()
            ops = {
                "base": base,
                "q9g16": partial(mp.run, c.y, c.weights, 9, 16, 16, transfer),
                "q10g32": partial(mp.run, c.y, c.weights, 10, 32, 16, transfer),
            }
            row = dict(chunk=int(k), layer=c.layer, rank=rank, accuracy={})
            specs = [(2, g) for g in (8, 16, 32, 64, 128, 256, 512)] + [
                (1, 8),
                (1, 16),
                (1, 32),
                (3, 32),
                (3, 64),
                (3, 512),
                (4, 128),
            ]
            if a.sweep:
                specs = [(2, 32), (2, 64), (2, 128), (2, 512), (3, 64)]
            for e, g in specs:
                gold = allreduce(float_reference(c.out, e, g)).bfloat16()
                blocks = (
                    [(512, 4, 1024, 4)]
                    if not a.sweep
                    else [
                        (256, 2, 512, 4),
                        (512, 4, 512, 4),
                        (512, 4, 1024, 4),
                        (512, 2, 1024, 4),
                        (1024, 4, 1024, 4),
                        (1024, 8, 1024, 8),
                        (1024, 8, 2048, 8),
                        (2048, 8, 2048, 8),
                    ]
                )
                for b, w, rb, rw in blocks:
                    if g > b or g > rb:
                        continue
                    name = f"e{e}m7g{g}" + (f"_{b}_{w}_{rb}_{rw}" if a.sweep else "")
                    fn = ops[name] = partial(
                        fp.run, c.y, c.weights, e, g, transfer, b, w, rb, rw
                    )
                    res = {}
                    test = assess(partial(fn, res=res), c, expected, gold)
                    t = fn().float()
                    disagree = int((allreduce(t.clone()) != 2 * t).sum())
                    print("CHECK", rank, k, name, test, disagree, flush=True)
                    assert not disagree and test["torch_mismatch"] == 0
                    test.update(wire=fp.wire(e, g), disagree=disagree, resources=res)
                    row["accuracy"][name] = test
            row["bench"] = measure(ops, a.repeats)
            if a.trace:
                row["trace"] = {
                    name: diagnose(rank, ops[name], str(i))
                    for i, name in enumerate(
                        ["base", "q9g16", "q10g32", "e2m7g64", "e2m7g512", "e3m7g64"]
                    )
                }
            rows.append(row)
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
            vals = sorted(
                (round(row["bench"][name]["ms"], 4), name, round(t["max_row"] * 100, 5))
                for name, t in row["accuracy"].items()
            )
            print("RESULT", rank, k, vals[:10], flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
