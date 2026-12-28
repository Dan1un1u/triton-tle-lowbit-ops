"""T150 dual-rank Down and complete merge incl. true transfers; per-codec references."""

from datetime import timedelta
import json
from pathlib import Path
from functools import partial

import torch
import torch.distributed as dist

from seq_interleave_test import prepare, down
from seg_tp import measure, diagnose
from peer_combine import Pair
import seq_uneven
import seq_stream
import seq_down
import micro as m


def test(rank, pair, c, a):
    x, w, y = prepare(c, rank)
    assert torch.equal(down(x).view(torch.int16), y.view(torch.int16))
    refs = [seq_down.combine(y, w, pack=v) for v in [True, False]]
    ops = {"wave": partial(seq_uneven.best, pair, x, w)}
    tags = {"wave": 0}
    for k in map(int, a.plain.split(",")):
        tag = "bf" if k else "ep"
        ops[tag + "_gather"] = partial(
            lambda pack: seq_down.combine(down(x), w, pack=pack), k == 0
        )
        tags[tag + "_gather"] = k
        for z in a.split.split(","):
            cols, _, gr = z.partition("x")
            sizes = tuple(256 * int(i) for i in cols)
            key = tag + "_" + z
            ops[key] = partial(
                seq_stream.run, pair, x, w, sizes, int(gr or 128), bool(k)
            )
            tags[key] = k
    infos = {}
    for t, fn in ops.items():
        if t == "wave" or "gather" in t:
            v = fn()
        else:
            v, b = fn(info=infos.setdefault(t, {}), retain=True)
            assert torch.equal(b.view(torch.int16), y.view(torch.int16)), t
        assert torch.equal(v.view(torch.int16), refs[tags[t]].view(torch.int16)), t
    timings = measure(ops, a.repeats)
    for k, f in ops.items():
        torch.testing.assert_close(
            f().view(torch.int16), refs[tags[k]].view(torch.int16), rtol=0, atol=0
        )
    results = dict(
        rank=rank,
        chunk=c.chunk,
        layer=c.layer,
        scenario=c.scenario,
        bench=timings,
        regs=infos,
        bitwise=True,
    )
    if a.trace:
        results["trace"] = {k: diagnose(rank, f, k) for k, f in ops.items()}
    print(
        "STREAM",
        rank,
        c.chunk,
        {k: round(v["ms"], 5) for k, v in timings.items()},
        flush=True,
    )
    return results


def main(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/dual.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            rows.append(test(rank, pair, m.load(rank, ch), a))
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument("--split", default="8,62,71,53,431,422,521,332,3221")
    p.add_argument("--plain", default="0,1")
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
