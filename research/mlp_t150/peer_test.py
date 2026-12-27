"""Direct TP=2 exchange and peer reduction. Each invocation owns its process group."""

from datetime import timedelta
import json
from pathlib import Path
import torch
import torch.distributed as dist
import micro as m
from seg_tp import allreduce, measure, diagnose
from peer_combine import Pair, exchange, pull, duplex


def verify(y, ref, where):
    err = (y.float() - ref.float()).reshape(-1)
    diff = (y.view(torch.int16) != ref.view(torch.int16)).sum()
    gap = float((err.norm() / ref.float().norm().clamp_min(1e-20)).item())
    dist.all_reduce(diff)
    if int(diff):
        print("ERROR", where, int(diff), gap, flush=True)
        raise ValueError("mismatched BF16 output")


def changing(rank, pair, c, op):
    # Deliberately vary writer completion and tensor contents without queue drains.
    history = []
    for j in range(23):
        a = c.out * (j + 1 if rank else 1 - j / 16)
        if j % 4 == 0:
            a[::129].zero_()
        if j % 4 == 1:
            a[::129, ::3] = 40 * (rank + 2)
        if j % 2 == rank:
            for _ in range(2):
                a = a.clone()
        history.append((a, op(pair, a, c.weights, 1024, 4, False)))
    for j, (a, v) in enumerate(history):
        verify(v, allreduce(a), "changing" + str(j))


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/tp.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    rows = []
    try:
        with torch.no_grad():
            pair = Pair()
            print("peer mapping ready", rank, flush=True)
            for ci in args.chunks.split(","):
                c = m.setup(m.prepare(m.load(rank, int(ci))))
                operation = duplex if args.duplex else pull if args.pull else exchange
                changing(rank, pair, c, operation)
                expected = allreduce(c.out.clone())
                fns = {
                    "reduce_tp": lambda c=c: allreduce(m.reduce(c, c.y)),
                    "tp_clone": lambda c=c: allreduce(c.out.clone()),
                    "exchange_copy": lambda c=c: operation(
                        pair, c.out, c.weights, 1024, 4, False
                    ),
                }
                configs = [(1024, 4), (2048, 8), (512, 2), (256, 1)]
                if args.sweep:
                    configs.extend(
                        [
                            (512, 1),
                            (512, 4),
                            (1024, 2),
                            (1024, 8),
                            (2048, 4),
                            (2048, 16),
                            (256, 4),
                        ]
                    )
                for k in configs:
                    fns[str(k)] = lambda k=k, c=c: operation(pair, c.y, c.weights, *k)
                for k, fn in fns.items():
                    verify(fn(), expected, k)
                data = measure(fns, args.repeats)
                for k, fn in fns.items():
                    verify(fn(), expected, k)
                print(
                    "RESULT",
                    rank,
                    c.layer,
                    {k: round(v["ms"], 4) for k, v in data.items()},
                    flush=True,
                )
                traces = (
                    {k: diagnose(rank, fns[k], k) for k in ("reduce_tp", "(1024, 4)")}
                    if args.trace
                    else None
                )
                rows.append(
                    dict(
                        **m.describe(c),
                        bitwise=True,
                        rotating=23,
                        measurements=data,
                        traces=traces,
                    )
                )
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows, indent=1))
                del c, fns, expected
            pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--pull", action="store_true")
    p.add_argument("--duplex", action="store_true")
    options = p.parse_args()
    assert torch.cuda.device_count() == 2
    torch.multiprocessing.spawn(worker, args=(options,), nprocs=2, join=True)
