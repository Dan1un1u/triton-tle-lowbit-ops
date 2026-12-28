"""Test consecutive E2M7 sends and include the full peer exchange in each timer."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json
import torch
import torch.distributed as dist
import micro as m
import seq_contiguous as cc
import seq_ladder as sp
from seg_tp import diagnose, measure
from peer_combine import Pair
from seq_interleave_test import prepare


def trial(pair, c, a):
    rank = pair.rank
    x, w, y = prepare(c, rank)
    ref = partial(cc.run, pair, x, w, (1536, 128, 16, 2, 0, 0))
    want, raw = ref(retain=True)
    assert torch.equal(raw.view(torch.int16), y.view(torch.int16))
    ops = {"line": ref}
    info = {}
    for name in a.specs.split(","):
        widths, *opts = name.split("_")
        n = len(widths)
        params = list(map(int, opts)) or ([128] * (n - 1) + [16, 32])
        assert len(params) == n + 1
        cfg = (
            tuple(256 * int(d) for d in widths),
            tuple(params[:-2]),
            params[-2],
            params[-1],
        )
        ops[name] = partial(sp.run, pair, x, w, cfg)
        ob, tmp = ops[name](retain=True, info=info.setdefault(name, {}))
        for f, g in ((tmp, raw), (ob, want)):
            torch.testing.assert_close(
                f.view(torch.int16), g.view(torch.int16), rtol=0, atol=0
            )
    bench = measure(ops, a.repeats)
    for key, op in ops.items():
        assert torch.equal(op().view(torch.int16), want.view(torch.int16)), key
    result = dict(
        rank=rank,
        chunk=c.chunk,
        scenario=c.scenario,
        layer=c.layer,
        bench=bench,
        regs=info,
        bitwise=True,
    )
    if a.trace:
        result["trace"] = {n: diagnose(rank, f, n) for n, f in ops.items()}
    print(
        "LADDER",
        rank,
        c.chunk,
        {k: round(z["ms"], 4) for k, z in bench.items()},
        flush=True,
    )
    return result


def main(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/ladder.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for sc in a.scenarios.split(","):
                rows.append(trial(pair, m.load(rank, ch, sc), a))
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--specs", default="62,71,53,521,431,422,332,3221,2321")
    p.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
