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
import seq_contiguous as cc
import seq_down
import micro as m


def test(rank, pair, c, a):
    x, w, y = prepare(c, rank)
    assert torch.equal(down(x).view(torch.int16), y.view(torch.int16))
    refs = [seq_down.combine(y, w, pack=v) for v in [True, False]]
    ops = {"wave": partial(seq_uneven.best, pair, x, w)}
    tags = {"wave": 0}
    ops["wire"] = partial(
        seq_stream.run, pair, x, w, (512, 768, 512, 256), 128, True, 16
    )
    tags["wire"] = 1
    for j in range(2):
        refs.append(torch.cat((refs[j].chunk(2)[rank],) * 2))
    for z in a.specs.split(","):
        cfg = tuple(map(int, z.split("_")))
        ops[z] = partial(cc.run, pair, x, w, cfg)
        tags[z] = int(cfg[3] == 5) + 2 * cfg[-1]
    infos = {}
    for t, fn in ops.items():
        if t in ("wave", "wire"):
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
        "PUT",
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
            for scenario in a.scenarios.split(","):
                rows.append(test(rank, pair, m.load(rank, ch, scenario), a))
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument(
        "--specs",
        default=",".join(f"1536_128_16_{i}_0_{j}" for i in range(6) for j in (0, 1)),
    )

    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
