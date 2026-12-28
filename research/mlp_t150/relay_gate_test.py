"""Gate IPC and complete sorted-input to post-TP controls on paired T150 dies."""

import json
from datetime import timedelta
from functools import partial
from pathlib import Path
import torch
import torch.distributed as dist
import micro as m
import owner_split
from owner_split_test import base
from seg_tp import measure, diagnose
from peer_combine import Pair
import relay_gate as rg
import seq_path
import seq_contiguous as cc


def compare(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert torch.equal(
        x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
    )


def trial(pair, c, a):
    seq_path.mirror.clear()
    rank = pair.rank
    halves = seq_path.buffers(c, 0, rank, dist.group.WORLD)
    mine = halves[rank]
    other = halves[1 - rank]
    sl = slice(4096 * rank, 4096 * (1 + rank))
    rev = slice(4096 * (1 - rank), 4096 * (2 - rank))
    ids = c.ids[sl]
    for d in [c.codes, c.scales, c.ids, c.weights]:
        copy = d.clone()
        dist.broadcast(copy, src=0)
        compare(copy, d)
    _, q, s, ix, dp = base(c.codes[sl], c.scales[sl], ids, *halves)
    theirs, _, _, _, _ = base(c.codes[rev], c.scales[rev], c.ids[rev], *halves)
    env = c.codes, c.scales, ids
    all_ids = torch.arange(128, dtype=torch.int32, device=ids.device)
    hot = torch.full_like(all_ids, -1)
    weights = c.weights.view(2, -1)[rank]

    def down(f):
        q0, s0, ix0, dp0 = f()
        params = (q0, halves[0][2], halves[1][2], s0, halves[0][3], ix0, *dp0)
        return cc.run(pair, params, weights, (1536, 128, 16, 2, 0, 0))

    ctrl = {
        "wide": partial(owner_split.run, pair, *env, mine, other, all_ids, 4),
        "bf16": partial(owner_split.run, pair, *env, mine, other, hot, 2),
    }
    result = down(lambda: (q, s, ix, dp))
    local = base(c.codes[sl], c.scales[sl], ids, *halves)[0]
    proof = {}
    for spec in a.specs.split(","):
        pack, walk = map(int, spec.split("_"))
        f = partial(rg.run, pair, *env, mine, pack, walk)
        info = {}
        qr, sr, ixr, dpr, y0, y1, x0, s0 = f(retain=True, info=info)
        for x, y in [
            (qr, q),
            (sr, s),
            (ixr, ix),
            (y0, local.chunk(2)[rank]),
            (y1, theirs.chunk(2)[rank]),
            *zip(dpr, dp),
        ]:
            compare(x, y)
        tok = ix.long() // 8
        compare(x0, c.codes[sl][tok])
        compare(s0.view(-1), c.scales[sl].view(-1)[tok])
        compare(down(f), result)
        ctrl[spec] = f
        proof[spec] = info
    for n in ("wide", "bf16"):
        compare(down(ctrl[n]), result)
    fns = (
        ctrl if not a.through_tp else {key: partial(down, f) for key, f in ctrl.items()}
    )
    bench = measure(fns, a.repeats)
    for f in ctrl.values():
        compare(down(f), result)
    row = dict(
        rank=rank,
        chunk=c.chunk,
        layer=c.layer,
        scenario=c.scenario,
        bitwise=True,
        through_tp=a.through_tp,
        bench=bench,
        proof=proof,
    )
    if a.trace:
        row["trace"] = {name: diagnose(rank, fn, name) for name, fn in fns.items()}
    print(
        "RELAY",
        rank,
        c.chunk,
        c.scenario,
        {k: round(v["ms"], 4) for k, v in bench.items()},
        flush=True,
    )
    return row


def main(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/relay.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for scenario in a.scenarios.split(","):
                rows.append(trial(pair, m.load(rank, ch, scenario), a))
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument("--through-tp", action="store_true")
    p.add_argument("--specs", default="0_0,4_0,8_0,16_0,32_0,64_0,8_1,8_2,16_2")
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
