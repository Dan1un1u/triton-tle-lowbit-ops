"""A/B at identical aggregate per-element bit budgets. PyTorch computes both partials."""

from datetime import timedelta
from functools import partial
import json
from pathlib import Path
import torch
import torch.distributed as dist
import micro as m
from seg_tp import measure, allreduce, diagnose
import tp_codec as tc
import tp_precision as mp
from tp_codec_test import assess


from tp_reference import reference


def worker(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/pair.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    rows = []
    try:

        def collective(x):
            return allreduce(x.clone())

        tc.check_bytes(rank, torch.device("cuda", rank), collective)
        for k in a.chunks.split(","):
            c = m.setup(m.prepare(m.load(rank, int(k))))

            def base():
                return allreduce(m.reduce(c, c.y))

            expected = base()
            ops = {
                "base": base,
                "g8": partial(tc.compressed_sum, c.y, c.weights, 9, 8, collective),
            }
            row = dict(chunk=int(k), layer=c.layer, rank=rank, accuracy={})
            specs = [
                (8, 8, 16),
                (8, 8, 8),
                (8, 4, 8),
                (9, 16, 16),
                (9, 32, 16),
                (9, 64, 16),
                (9, 16, 8),
                (9, 8, 8),
                (10, 32, 16),
                (10, 64, 16),
                (10, 128, 16),
                (10, 256, 16),
                (10, 512, 16),
            ]
            if a.sweep:
                specs = [(9, 16, 16), (9, 32, 16), (8, 8, 8), (10, 128, 16)]
            for n, g, s in specs:
                z, excess = reference(c.out, n, g, s)
                gold = (allreduce(z) * (1.0 / ((1 << (n - 1)) - 1))).bfloat16()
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
                for b, nw, rb, rw in blocks:
                    if g > b:
                        continue
                    key = f"q{n}g{g}s{s}" + (f"_{b}_{nw}_{rb}_{rw}" if a.sweep else "")
                    fn = ops[key] = partial(
                        mp.run, c.y, c.weights, n, g, s, collective, b, nw, rb, rw
                    )
                    test = assess(fn, c, expected, gold)
                    agree = fn().float()
                    different = int((allreduce(agree.clone()) != 2 * agree).sum())
                    assert different == 0 and test["reference"] < 0.01, (
                        key,
                        different,
                        test,
                    )
                    test.update(
                        excess=excess, nonidentical=different, wire=mp.wire(n, g, s)
                    )
                    row["accuracy"][key] = test
            row["bench"] = measure(ops, a.repeats)
            if a.trace and not a.sweep:
                row["trace"] = {
                    name: diagnose(rank, ops[name], str(i))
                    for i, name in enumerate(
                        ["base", "g8", "q8g8s8", "q9g16s16", "q10g128s16"]
                    )
                }
            rows.append(row)
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
            vals = sorted(
                (round(row["bench"][name]["ms"], 4), name, round(t["max_row"] * 100, 4))
                for name, t in row["accuracy"].items()
            )
            print("RESULT", rank, k, vals[:6], flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
