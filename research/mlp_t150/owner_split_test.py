"""Joint owner split including real IPC, dynamic plan, both fences and row quantization."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json
import torch
import torch.distributed as dist
import fanout
import micro as m
import mlp_kernels as mk
import order
import seq_path
import seq_shard
import owner_split
from gate_ownership import top, portions
from peer_combine import Pair
from seg_tp import measure, diagnose


def base(codes, scales, ids, left, right, pre=None):
    inv, ix, _, (g, d) = (
        order.sort(ids, 256, 1, True, 1, True, False) if pre is None else pre
    )
    ec, es = fanout.expand(codes, scales, inv, 1, 512, 1)
    z = torch.empty((65536, 384), device=ec.device, dtype=torch.bfloat16)
    seq_shard._two_halves[(g[-1].numel() * 6,)](
        ec,
        left[0],
        right[0],
        es,
        left[1],
        right[1],
        *g,
        z,
        256,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    q = torch.empty_like(z, dtype=torch.int8)
    s = torch.empty(65536, device=ec.device, dtype=torch.float32)
    mk._finish_packed[(32768,)](z, q, s, 2, num_warps=2, enable_fp_fusion=False)
    return z, q, s, ix, d


def mirror(table, peer, device):
    selected = sorted(table)
    idx = [-1] * 128
    for i, e in enumerate(selected):
        idx[e] = i
    keep = torch.tensor(idx, dtype=torch.int32, device=device)
    if len(selected) == 128:
        return peer, keep
    active = torch.tensor(selected or [0], dtype=torch.long, device=device)
    return tuple(x.index_select(0, active) for x in peer[:2]), keep


def trial(pair, c, a):
    seq_path.mirror.clear()
    rank = pair.rank
    halves = seq_path.buffers(c, 0, rank, dist.group.WORLD)
    sl = slice(4096 * rank, 4096 * (rank + 1))
    ids = c.ids[sl]
    lookup = order.sort(ids, 256, 1, True, 1, True, False) if a.sorted else None
    original = partial(base, c.codes[sl], c.scales[sl], ids, *halves, pre=lookup)
    z, q, s, ix, d = original()
    counts = [
        torch.bincount(h.reshape(-1).cpu().long(), minlength=128).tolist()
        for h in c.ids.chunk(2)
    ]
    total = [x + y for x, y in zip(*counts)]
    stats = {}
    ops = {"full": original}
    for name in a.policies.split(","):
        root, _, spec = name.partition(":")
        tag = root.rstrip("r")
        reverse = root.endswith("r")
        mode = (
            0
            if tag == "ordered"
            else 1
            if tag == "tails"
            else 3
            if tag.startswith("mix")
            else 2
        )
        if tag.startswith("wide"):
            mode = int(tag[4:])
        if tag.startswith("big"):
            mode = 8
        n = (
            int(tag[3:])
            if tag.startswith(("mix", "hot", "big"))
            else 0
            if tag == "unique"
            else 128
        )
        right, keep = mirror(top(total, n), halves[1 - rank], ids.device)
        f = partial(
            owner_split.run,
            pair,
            c.codes,
            c.scales,
            ids,
            halves[rank],
            right,
            keep,
            mode,
            reverse,
            pre=lookup,
            scatter=tuple(map(int, spec.split("x"))) if spec else None,
        )
        info = dict(n=n)
        act, code, sc, index, dp, plan = f(retain=True, info=info)
        assert all(torch.equal(x, y) for x, y in zip(dp, d))
        changed = [
            int((u.view(torch.uint8) != v.view(torch.uint8)).sum())
            for u, v in ((act, z), (code, q), (sc, s), (index, ix))
        ]
        info["diff"] = changed
        p = plan.cpu()
        info["in_rows"] = int(p[5].sum())
        info["out_rows"] = int((p[2] - p[3]).sum())
        info["tiles"] = int(p[6, -1])
        assert 0 < info["tiles"] <= 640
        if tag != "ordered" and not tag.startswith(("mix", "big")):
            check = portions(*counts, tag)
            assert info["in_rows"] == sum(x[1 - rank] for x in check)
            assert info["out_rows"] == sum(x[rank] for x in check)
        print("OWNER", rank, c.layer, name, info, flush=True)
        assert not any(changed)
        ops[name] = f
        stats[name] = info
    times = measure(ops, a.repeats)
    for k, fn in ops.items():
        if k != "full":
            actual, sc, index, dp = fn()
            assert all(
                torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for x, y in ((actual, q), (sc, s), (index, ix))
            )
    print(
        "REPLAY",
        rank,
        c.layer,
        {k: round(v["ms"], 4) for k, v in times.items()},
        flush=True,
    )
    row = dict(
        rank=rank,
        layer=c.layer,
        chunk=c.chunk,
        scenario=c.scenario,
        bench=times,
        stats=stats,
        bitwise=True,
    )
    if a.trace:
        row["trace"] = {k: diagnose(rank, f, k) for k, f in ops.items()}
    return row


def main(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/tails.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for case in a.scenarios.split(","):
                rows.append(trial(pair, m.load(rank, ch, case), a))
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument("--sorted", action="store_true")
    p.add_argument(
        "--policies",
        default="ordered,tails,tailsr,hot96,hot80,hot64,hot48,unique,mix80,mix64",
    )
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
