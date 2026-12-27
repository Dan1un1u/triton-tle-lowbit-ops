"""Independent, dynamic, per-transfer test of the small Decode transport.

One-hot route picks a changing vector of small exact integers. The peer
vector and therefore the sum are known independently on-device, without a
second exchange. Every invocation and every column is checked in the graph.
"""

from datetime import timedelta
from pathlib import Path
import json
import ctypes as C
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from peer_combine import Pair, require
from decode_packet import Endpoint
from packet_test import barrier
import micro as m


@triton.jit
def _make(X, W, Tick, RANK: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    t = tl.load(Tick) + 1
    v = ((i * 17 + t * (39 + RANK * 14) + RANK * 43) % 251) - 125
    tl.store(X + i, v)
    if tl.program_id(0) == 0:
        j = tl.arange(0, 8)
        tl.store(W + j, (j == ((t + RANK * 5) & 7)).to(tl.float32))


@triton.jit
def _validate(Y, Tick, Fail):
    c = tl.program_id(0) * 256 + tl.arange(0, 256)
    t = tl.load(Tick) + 1
    a = (((((t & 7) * 2048) + c) * 17 + t * 39) % 251) - 125
    b = ((((((t + 5) & 7) * 2048) + c) * 17 + t * 53 + 43) % 251) - 125
    mismatch = tl.sum((tl.load(Y + c).to(tl.int32) != (a + b)).to(tl.int32), 0)
    tl.atomic_add(Fail + tl.program_id(0), mismatch, sem="relaxed")


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/packet.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=150),
    )
    try:
        pair = Pair(words=4096)
        val = C.c_int()
        require(pair.lib.cudaDeviceGetP2PAttribute(C.byref(val), 3, rank, 1 - rank))
        assert val.value == 1
        e = Endpoint(pair, 64, 1, args.limit, args.mode)
        x = torch.empty((8, 2048), device="cuda", dtype=torch.bfloat16)
        w = torch.empty((1, 8), device="cuda", dtype=torch.float32)
        lag = torch.zeros(1048576, device="cuda")
        tick = torch.zeros(1, device="cuda", dtype=torch.int32)
        error = torch.zeros(8, dtype=torch.int32, device="cuda")

        def run(delay):
            _make[(64,)](x, w, tick, rank, num_warps=2)
            if delay:
                lag.add_(1)
            y = e.run(x, w)
            _validate[(8,)](y, tick, error, num_warps=2)
            tick.add_(1)

        run(True)
        barrier()
        # Precompile without timing, then use a fresh dedicated epoch state.
        e = Endpoint(pair, 64, 1, args.limit, args.mode)
        tick.zero_()
        error.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for j in range(48):
                run(j == (3 if rank == 1 else 29))
        barrier()
        for _ in range(args.repeats):
            graph.replay()
        barrier()
        status = e.report()
        status.update(
            mode=args.mode,
            rank=rank,
            attempts=int(tick.item()),
            values=int(tick.item()) * 2048,
            wraps=int(tick.item()) // 65536,
            wrong=int(error.sum()),
            delay_observed=float(lag[0]),
        )
        Path(f"/reports/rows{rank}.json").write_text(json.dumps(status))
        print("RESULT", rank, status, flush=True)
        pair.close()
        assert (
            status["attempts"] == status["least"] == status["most"] == args.repeats * 48
        )
        assert status["wrong"] == status["timeouts"] == 0
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument(
        "--mode",
        choices=["push_twoatomic", "push_two_sysatomic"],
        default="push_two_sysatomic",
    )
    p.add_argument("--limit", default=16384, type=int)
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
