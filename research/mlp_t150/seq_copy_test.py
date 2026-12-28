"""Compare the same packed buffers with real ordered cross-device copies on one vs two streams."""

import json
from pathlib import Path
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist

from peer_combine import Pair
from seq_interleave_test import prepare
from seg_tp import measure, diagnose
import seq_copy
import seq_down
import seq_stream
import seq_uneven
import micro


def trial(pair, aux, c, args):
    params, w, y = prepare(c, pair.rank)
    ref = [seq_down.combine(y, w, pack=bool(j)) for j in (0, 1)]
    fns = {
        "wave": partial(seq_uneven.best, pair, params, w),
        "wire": partial(
            seq_stream.run, pair, params, w, (512, 768, 512, 256), 128, True, 16
        ),
    }
    check = {"wave": 1, "wire": 0}
    for packed in map(int, args.pack.split(",")):
        for serial in map(int, args.serial.split(",")):
            for stripe in args.stripes.split(","):
                cells, _, g = stripe.partition("x")
                tag = f"{packed}_{serial}_{stripe}"
                widths = tuple(int(c) * 256 for c in cells)
                f = partial(
                    seq_copy.run,
                    pair,
                    params,
                    w,
                    aux,
                    widths,
                    bool(packed),
                    bool(serial),
                    int(g or 32),
                )
                output, material = f(retain=True)
                assert torch.equal(material.view(torch.int16), y.view(torch.int16))
                assert torch.equal(
                    output.view(torch.int16), ref[packed].view(torch.int16)
                ), tag
                fns[tag] = f
                check[tag] = packed
                print("COPY_READY", pair.rank, c.chunk, tag, flush=True)
    timing = measure(fns, args.repeats)
    for k, fn in fns.items():
        assert torch.equal(fn().view(torch.int16), ref[check[k]].view(torch.int16)), k
    row = dict(
        rank=pair.rank,
        chunk=c.chunk,
        layer=c.layer,
        scenario=c.scenario,
        bitwise=True,
        bench=timing,
    )
    print(
        "COPY_DONE",
        pair.rank,
        c.layer,
        {k: round(v["ms"], 4) for k, v in timing.items()},
        flush=True,
    )
    if args.trace:
        row["trace"] = {k: diagnose(pair.rank, f, k) for k, f in fns.items()}
    return row


def worker(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/copy.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        pair = Pair()
        aux = torch.cuda.Stream()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for name in a.scenarios.split(","):
                rows.append(trial(pair, aux, micro.load(rank, ch, name), a))
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        torch.cuda.synchronize()
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = micro.arguments()
    p.add_argument("--stripes", default="8,44,62,332,2321,2222")
    p.add_argument("--serial", default="1,0")
    p.add_argument("--pack", default="0,1")
    p.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
