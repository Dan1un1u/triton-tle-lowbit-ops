"""Repeat the projected and striped Down with alternating operands on a single board.

The receiver uses the header collective to order the direct writes. Exercise
slot reuse, an asymmetric local stall, every output element and every column.
"""

from datetime import timedelta
from pathlib import Path
import json
import torch
import torch.distributed as dist
import micro as m
import seq_down as sd
import seq_interleave as si
from peer_combine import Pair
from seq_interleave_test import prepare, down
from seq_push_stress import _check


def test(rank, a):
    x, w, y = prepare(m.load(rank, 3), rank)
    assert torch.equal(down(x), y)
    pair = Pair()
    # Include zeros, alternating signs and high values. Values fit the original INT8 dot.
    operands = []
    refs = []
    for j in range(11):
        z = x[0] if j == 0 else x[0].roll(17 * j, dims=0)
        q = (z, *x[1:])
        weights = w if j == 0 else w * ((j - 3) * (-1) ** (rank + j))
        operands.append((q, weights))
        refs.append(sd.combine(down(q), weights))
    delay = torch.empty_like(y[:2048])
    bad = torch.zeros(1, dtype=torch.int32, device=y.device)
    assert a.repeats > 2 * len(operands)
    if a.uneven:
        import seq_uneven
    if a.contiguous:
        import seq_contiguous
    for i in range(a.repeats):
        if rank == (i // 13) % 2 and i % 11 == 0:
            for _ in range(8):
                delay.copy_(y[:2048])
        k = (7 * i + i // 31) % len(operands)
        actual = (
            seq_contiguous.run(pair, *operands[k], (1536, 128, 16, 2, 0, 0))
            if a.contiguous
            else seq_uneven.best(pair, *operands[k])
            if a.uneven
            else si.run(
                pair, *operands[k], width=1024, g=128, mode=1, cluster=1, drain_g=16
            )
        )
        _check[(8192,)](actual, refs[k], bad, num_warps=8)
    verdict = dict(
        rank=rank,
        calls=a.repeats,
        checked=a.repeats * 8192 * 2048,
        changed=int(bad),
        inputs=len(operands),
        asymmetric=True,
        uneven=a.uneven,
        contiguous=a.contiguous,
    )
    pair.close()
    print(verdict, flush=True)
    Path(f"/reports/rows{rank}.json").write_text(json.dumps(verdict))
    assert verdict["changed"] == 0


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/stress.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        test(rank, args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    choices = p.add_mutually_exclusive_group()
    choices.add_argument("--uneven", action="store_true")
    choices.add_argument("--contiguous", action="store_true")
    opts = p.parse_args()
    torch.multiprocessing.spawn(worker, args=(opts,), nprocs=2, join=True)
