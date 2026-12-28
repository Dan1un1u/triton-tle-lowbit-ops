"""Optimistic token partitioning. Does a better split even pay for full routing?

Only 128 counters, aggregate timings and resource statistics are saved. A permutation
is never reused across inputs. Equality is required for every final BF16 word on
both dies. These upper-bound timings exclude the cost of making the permutation.
"""

import json
from functools import partial
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from peer_combine import Pair
from seg_tp import measure, diagnose
from expert_cut_test import project
import seq_path
import seq_uneven
import micro


def permutation(ids, tag, seed=725):
    # Pure diagnostics, never executed during model generation.
    idx = torch.arange(8192, dtype=torch.long)
    if tag == "canonical":
        return idx
    if tag == "stripe":
        return idx.view(-1, 2).t().reshape(-1)
    n = torch.bincount(ids.flatten(), minlength=128)
    if tag == "top1":
        key = ids[:, 0]
    elif tag.startswith("rare"):
        rank = n[ids] * 128 + ids
        minimum = rank.min(1).values
        key = minimum % 128
        if len(tag) > 4:
            threshold = int(tag[4:])
            key = torch.where(minimum // 128 <= threshold, key, 64)
    elif tag.startswith("cluster"):
        # Relax the balanced token/expert cut by alternating degree-normalized
        # projections, with the mean removed before each projection.
        g = torch.Generator().manual_seed(seed)
        e = torch.randn(128, generator=g, dtype=torch.float64)
        for _ in range(int(tag[7:])):
            value = e[ids].mean(1)
            updated = torch.zeros_like(e)
            updated.scatter_add_(
                0, ids.flatten(), (value - value.mean()).repeat_interleave(8)
            )
            e = updated / n.double().clamp_min(1)
            e = e / e.norm().clamp_min(1.0e-30)
        key = (e[ids].mean(1) * 1000000).long()
    elif tag.startswith("refine"):
        # A soft assignment to domains. Heavy experts need no special preference.
        # Leave exactly half the tokens on each die after each step.
        init = permutation(ids, "rare")
        indicator = torch.ones((8192,), dtype=torch.int64)
        indicator[init[:4096]] = -1
        for _ in range(int(tag[6:])):
            balance = torch.zeros(128, dtype=torch.int64)
            balance.scatter_add_(0, ids.flatten(), indicator.repeat_interleave(8))
            attraction = (balance * 1024) // n.clamp_min(1)
            key = (attraction[ids] * (256 // (1 + n[ids] // 16))).sum(1)
            order = (key * 8192 + idx).sort().indices
            indicator[order[:4096]] = -1
            indicator[order[4096:]] = 1
    else:
        raise ValueError(tag)
    return (key * 8192 + idx).sort().indices


def place(c, halves, p, rank):
    chosen = p[4096 * rank : 4096 * (rank + 1)]
    rows = (chosen[:, None] * 8 + torch.arange(8, device=p.device)[None, :]).reshape(-1)
    f, ne = project(c, *halves, rows)
    w = c.weights.view(-1, 8).index_select(0, chosen).contiguous().view(-1)
    count = torch.bincount(
        c.ids.index_select(0, chosen).long().cpu().flatten(), minlength=128
    )
    stats = dict(
        experts=ne,
        gate_rows=int(((count + 127) // 128).sum() * 128),
        gate_ctas=int(((count + 255) // 256).sum() * 6),
        down_rows=int(((count + 63) // 64).sum() * 64),
        down_ctas=int(((count + 127) // 128).sum() * 8),
        peak=int(count.max()),
    )
    return f, w, stats


def execute(fn, w, pair):
    return seq_uneven.best(pair, fn().args, w)


def trial(c, pair, a):
    seq_path.mirror.clear()
    rank = pair.rank
    halves = seq_path.buffers(c, 0, rank, dist.group.WORLD)
    assert torch.equal(halves[0][-1], halves[1][-1])
    ops = {}
    info = {}
    checks = {}
    ids = c.ids.cpu().long()
    source = ids.cuda()
    dist.broadcast(source, src=0)
    assert torch.equal(source.cpu(), ids)
    for tag in ["canonical"] + a.policies.split(","):
        cpu = permutation(ids, tag)
        assert torch.equal(cpu.sort().values, torch.arange(8192))
        p = cpu.to(c.ids.device)
        mirror = p.clone()
        dist.broadcast(mirror, src=0)
        assert torch.equal(mirror, p)
        f, w, stat = place(c, halves, p, rank)
        ops[tag] = partial(execute, f, w, pair)
        if a.gate:
            ops[tag + "_gate"] = f
        y = ops[tag]()
        if tag == "canonical":
            ref = y
        assert torch.equal(
            y.view(torch.int16), ref.index_select(0, p).view(torch.int16)
        ), tag
        info[tag] = stat
        checks[tag] = p
    t = measure(ops, a.repeats)
    for k, p in checks.items():
        assert torch.equal(
            ops[k]().view(torch.int16), ref.index_select(0, p).view(torch.int16)
        ), k
    print(
        "REORDER",
        rank,
        c.layer,
        {k: round(v["ms"], 4) for k, v in t.items()},
        flush=True,
    )
    row = dict(
        rank=rank,
        layer=c.layer,
        chunk=c.chunk,
        scenario=c.scenario,
        work=info,
        bench=t,
        bitwise=True,
    )
    if a.trace:
        row["trace"] = {k: diagnose(rank, f, k) for k, f in ops.items()}
    return row


def worker(rank, a):
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/parts.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=210),
    )
    try:
        pair = Pair()
        rows = []
        for j in map(int, a.chunks.split(",")):
            rows.append(trial(micro.load(rank, j), pair, a))
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = micro.arguments()
    p.add_argument(
        "--policies",
        default="stripe,top1,rare,rare128,rare256,cluster8,refine3,refine8",
    )
    p.add_argument("--gate", action="store_true")
    p.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
