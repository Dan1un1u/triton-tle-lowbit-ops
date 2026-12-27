"""One peer pair, shared ordered local reduction, physical link, independent reference."""

from functools import partial
from datetime import timedelta
import json
from pathlib import Path
import torch
import torch.distributed as dist
import micro as m
from seg_tp import measure, allreduce
import tp_codec as tc
import tp_float as fp
import tp_nine as nine
from tp_reference import float_reference
from tp_codec_test import assess


def worker(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/nine.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=150),
    )
    try:
        rows = []

        def transfer(x):
            return allreduce(x.clone())

        tc.check_bytes(rank, torch.device("cuda", rank), transfer)
        for scenario in a.scenarios.split(","):
            for k in a.chunks.split(","):
                c = m.setup(m.prepare(m.load(rank, int(k), scenario)))
                original = allreduce(c.out.clone())
                row = dict(
                    scenario=scenario,
                    layer=c.layer,
                    rank=rank,
                    chunk=int(k),
                    accuracy={},
                )
                ops = {}
                for e, g in [(2, 32), (1, 8), (1, 32)] + [
                    (0, u) for u in (8, 16, 32, 64, 128, 512)
                ]:
                    gold = allreduce(
                        float_reference(c.out, e, g) if e else nine.reference(c.out, g)
                    ).bfloat16()
                    name = f"e{e}m7g{g}" if e else f"e2m6g{g}"
                    if e:
                        fn = partial(fp.run, c.y, c.weights, e, g, transfer)
                    else:
                        fn = partial(nine.run, c.y, c.weights, g, transfer)
                    res = {}
                    test = assess(partial(fn, res=res), c, original, gold)
                    assert test["torch_mismatch"] == 0, test
                    t = fn().float()
                    assert torch.equal(allreduce(t.clone()), 2 * t)
                    test.update(wire=fp.wire(e or 1, g), resources=res)
                    row["accuracy"][name] = test
                    ops[name] = fn
                row["bench"] = measure(ops, a.repeats)
                print(
                    "RESULT",
                    rank,
                    k,
                    scenario,
                    [
                        (
                            n,
                            round(row["bench"][n]["ms"], 4),
                            round(v["max_row"] * 100, 3),
                        )
                        for n, v in row["accuracy"].items()
                    ],
                    flush=True,
                )
                rows.append(row)
                Path(f"/reports/rows{rank}.json").write_text(
                    json.dumps(rows, allow_nan=False)
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    a = m.arguments().parse_args()
    torch.multiprocessing.spawn(worker, args=(a,), nprocs=2, join=True)
