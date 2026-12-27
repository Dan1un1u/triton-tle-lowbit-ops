"""Bit-level repeated P2P checks with asymmetric rank progress and changing packet."""

from datetime import timedelta
from pathlib import Path
import json

import torch
import torch.distributed as dist
import triton
import triton.language as tl
import micro as m
import seq_path as sp
import seq_down as sd
from peer_combine import Pair
import seq_push


@triton.jit
def _check(X, Y, Flag):
    idx = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    a = tl.load(X + idx).to(tl.uint16, bitcast=True)
    b = tl.load(Y + idx).to(tl.uint16, bitcast=True)
    bad = tl.sum((a != b).to(tl.int32), 0)
    if bad:
        tl.atomic_or(Flag, 1)


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/push.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        pair = Pair()
        c = m.load(rank, 3)
        a, b = sp.buffers(c, 0, rank, dist.group.WORLD)
        y = sp.selected(c.codes, c.scales, c.ids, rank, a, b, late=True)
        weights = c.weights.view(2, -1)[rank]
        rows = [
            weights * (1 if (j // 2 + rank) % 2 else -1) * (0.079 + j * 1.21)
            for j in range(17)
        ] + [torch.zeros_like(weights)]
        expected = [sd.combine(y, w) for w in rows]
        flag = torch.zeros(1, device=y.device, dtype=torch.int32)
        delay = torch.empty_like(y[:2048])
        for j in range(args.repeats):
            k = (j * 7 + j // 17) % len(rows)
            if rank == (j // 8) % 2 and j % 9 == 0:
                for _ in range(8):
                    delay.copy_(y[:2048])
            z = seq_push.run(pair, y, rows[k], "high", 512, 4)
            _check[(8192,)](z, expected[k], flag, num_warps=8)
        result = dict(
            rank=rank,
            steps=args.repeats,
            values=args.repeats * 8192 * 2048,
            changed=int(flag),
            alternating=True,
        )
        Path(f"/reports/rows{rank}.json").write_text(json.dumps(result))
        print(result, flush=True)
        pair.close()
        assert result["changed"] == 0
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
