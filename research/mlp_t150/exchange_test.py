"""Can a direct 2-way exchange beat the 2-rank sum of packed bytes?
This uses the device process group, outside the model. Both ranks must
match the packed SUM and BF16 SUM outputs elementwise before timing.
"""

from datetime import timedelta
import json
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import micro as m
import tp_float as fp
from seg_tp import measure, allreduce
from tp_precision import _unzip


@triton.jit
def _read(X, row, i, R: tl.constexpr):
    lo = tl.load(X + i).to(tl.int32)
    idx = row[:, None] * 8 + tl.arange(0, 8)[None, :]
    pair = tl.load(X + 16777216 + idx).to(tl.int32)
    e = _unzip(_unzip(pair, R, 16, 4), R, 32, 2)
    d = tl.load(X + 20971520 + row).to(tl.int32)
    return fp._unshift(lo, e, d)


@triton.jit
def _combine_direct(A, B, Out, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    tl.store(Out + i, _read(A, row, i, R) + _read(B, row, i, R))


def direct(x, rank, method):
    y = torch.empty_like(x)
    n = x.numel()
    if method == "alltoall":
        sizes = [0, n] if rank == 0 else [n, 0]
        dist.all_to_all_single(y.view(-1), x.view(-1), sizes, sizes)
    elif method == "p2p":
        ops = [dist.P2POp(dist.isend, x, 1 - rank), dist.P2POp(dist.irecv, y, 1 - rank)]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
    else:
        raise ValueError(method)
    return y


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/peer.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    rows = []
    try:

        def xfer(x):
            return direct(x, rank, args.method)

        for chunk in args.chunks.split(","):
            c = m.setup(m.prepare(m.load(rank, int(chunk))))

            def base():
                return allreduce(m.reduce(c, c.y))

            def send():
                return fp.send(c.y, c.weights, 2, 32)

            def plain():
                y = m.reduce(c, c.y)
                return y + xfer(y)

            def packed():
                x = send()
                y = xfer(x)
                out = torch.empty_like(c.out)
                _combine_direct[(16384,)](
                    x, y, out, 32, num_warps=4, enable_fp_fusion=False
                )
                return out

            def compressed():
                return fp.run(c.y, c.weights, 2, 32, lambda x: allreduce(x.clone()))

            a = send()
            sample = c.out.clone()
            print("CHECK initiating", rank, args.method, flush=True)
            ref = allreduce(a.clone()) - a
            eq = [
                torch.equal(xfer(a), ref),
                torch.equal(base(), plain()),
                torch.equal(compressed(), packed()),
            ]
            print("CHECK equal", rank, eq, flush=True)
            assert all(eq)
            ops = dict(
                bf16_sum=base,
                bf16_direct=plain,
                e2_sum=compressed,
                e2_direct=packed,
                bf16_link=lambda: xfer(sample),
                e2_link=lambda: xfer(a),
                e2_clone=lambda: a.clone(),
                e2_link_sum=lambda: allreduce(a.clone()),
            )
            t = measure(ops, args.repeats)
            print(
                "RESULT",
                rank,
                chunk,
                {k: round(v["ms"], 5) for k, v in t.items()},
                flush=True,
            )
            rows.append(
                dict(
                    rank=rank,
                    method=args.method,
                    layer=c.layer,
                    chunk=int(chunk),
                    bitwise=eq,
                    bench=t,
                )
            )
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--method", choices=("alltoall", "p2p"), default="alltoall")
    a = p.parse_args()
    torch.multiprocessing.spawn(worker, args=(a,), nprocs=2, join=True)
