"""Measure the physical cost of a lossless two-rank exchange, with no model changes."""

from datetime import timedelta
import json
from pathlib import Path
import torch
import torch.distributed as dist
import micro as m
from seg_tp import measure, allreduce
from peer_test import verify


def gathered(x):
    y = torch.empty((2 * len(x),), device=x.device, dtype=x.dtype)
    dist.all_gather_into_tensor(y, x)
    return y


def exchange(x):
    return gathered(x.flatten()).view(2, 8192, 2048).sum(dim=0)


def exponent_profile(x):
    # Nonzero magnitude exponents are represented by integers 1..254.
    exp = (x.abs().view(torch.int16) >> 7).to(torch.int32)
    result = dict(
        zeros=int((x == 0).sum()),
        histogram=torch.bincount(exp.flatten(), minlength=256).tolist(),
    )
    for n in (8, 16, 32, 64, 128, 256, 512):
        e = exp.reshape(-1, n)
        span = e.amax(dim=1) - torch.where(e > 0, e, 255).amin(dim=1)
        result[n] = {k: int((span >= k).sum()) for k in (8, 15, 16, 31, 32)}
    return result


def worker(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/tp.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=150),
    )
    try:
        rows = []
        for chunk in a.chunks.split(","):
            c = m.setup(m.prepare(m.load(rank, int(chunk))))
            reference = allreduce(c.out.clone())
            verify(exchange(c.out), reference, "full BF16 exchange")
            ops = {
                "reduce_tp": lambda: allreduce(m.reduce(c, c.y)),
                "reduce_gather": lambda: exchange(m.reduce(c, c.y)),
            }
            buf = c.out.flatten().view(torch.uint8)
            for b in (8, 9, 10, 12, 13, 14, 16):
                n = buf.numel() * b // 16
                q = buf[:n]
                tmp = torch.zeros_like(q)
                ops["gather_" + str(b)] = lambda q=q: gathered(q)
                ops["allreduce_" + str(b)] = lambda tmp=tmp: allreduce(tmp)
            t = measure(ops, a.repeats)
            print("RESULT", rank, chunk, [(k, round(v["ms"], 4)) for k, v in t.items()])
            rows.append(
                dict(rank=rank, chunk=chunk, stats=exponent_profile(c.out), bench=t)
            )
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    a = m.arguments().parse_args()
    torch.multiprocessing.spawn(worker, args=(a,), nprocs=2, join=True)
