"""Two-rank, strictly lossless TP BF16 trial, including each overflow check and any retry."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json
import torch
import torch.distributed as dist
import micro as m
import tp_codec as tc
import tp_float as fp
import tp_exact as tcx
from seg_tp import allreduce, measure, diagnose


def transfer(x):
    return allreduce(x.clone())


def independent(x, e, g):
    # Build all payload bytes from the reference BF16 sum in PyTorch.
    words = x.contiguous().view(torch.int16).reshape(-1, g).to(torch.int32) & 65535
    exp = (words >> 7) & 255
    high = exp.amax(1)
    diff = high[:, None] - exp
    low = (words & 127) | ((words >> 8) & 128)
    pairs = (diff[:, ::2] & 15) + 16 * (diff[:, 1::2] & 15)
    if e == 5:
        fifth = ((diff >> 4) & 1).reshape(-1, 8)
        extra = (
            fifth * (1 << torch.arange(8, device=x.device, dtype=torch.int32))
        ).sum(1, dtype=torch.int32)
        fail = bool((diff > 31).any())
    else:
        full = (diff >> 4) * g + torch.arange(g, device=x.device, dtype=torch.int32)
        extra = torch.where(diff >= 16, full, 0).amax(1)
        fail = bool(((diff >= 16).sum(1) > 1).any()) or bool((extra > 255).any())
    out = torch.cat([p.flatten().to(torch.uint8) for p in (low, pairs, high, extra)])
    return out, int(fail)


def check_extremes(rank, dev):
    records = []
    for e, g in [(4, 16), (4, 32), (5, 32), (5, 512)]:
        # Covers all signs, fractions and adjacent exponent bins in order.
        t = torch.arange(65536, device=dev, dtype=torch.int32)
        t = torch.where((t & 0x7F80) == 0x7F80, t - 128, t)
        t = t.repeat(256).view(8192, 2048).to(torch.int16).view(torch.bfloat16)
        # Check steady-state groups, including mantissas and both signs.
        for pattern in ("adjacent", "one", "both", "zero", "wide"):
            x = t.clone()
            if pattern in ("one", "both", "wide"):
                x.fill_(1.0 if rank == 1 else -2.0)
                if pattern == "one" and rank == 0 or pattern == "both":
                    x[0, 0] = 2.0**-56
                    x[0, 1] = -(2.0**-40)
                if pattern == "wide":
                    x[:, ::g] = 2.0**-21
            if pattern == "zero":
                x.zero_()
            a = tcx.send(x, None, e, g, red=False)
            gold, overflow = independent(x, e, g)
            assert torch.equal(gold, a[:-256]) and overflow == int(a[-256])
            st = transfer(a)
            flag = int(st[-256].item())
            if pattern in ("adjacent", "zero", "wide"):
                assert flag == 0, (pattern, e, g, flag)
            else:
                assert flag == (1 if pattern == "one" else 2)
            if flag:
                y = transfer(x)
            else:
                y = tcx.receive(a, st, e, g)
                # Decode the individual local packet as well as the sum.
                local = tcx.receive(a, a.clone(), e, g)
                assert torch.equal(x, local)
            ref = transfer(x)
            assert torch.equal(y, ref)
            records.append([e, g, pattern, flag])
    return records


def worker(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/check.init",
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=200),
    )
    try:
        device = torch.device("cuda", rank)
        tc.check_bytes(rank, device, transfer)
        rows = dict(rank=rank, check=check_extremes(rank, device), cases=[])
        target = Path(f"/reports/rows{rank}.json")
        for ch in a.chunks.split(","):
            c = m.setup(m.prepare(m.load(rank, int(ch))))

            def base():
                return allreduce(m.reduce(c, c.y))

            gold = base()
            ops = {
                "bf16": base,
                "e2m7": partial(fp.run, c.y, c.weights, 2, 32, transfer),
            }
            row = dict(chunk=ch, layer=c.layer, settings={})
            settings = [
                (e, g, 512, 1024, 4) for e in (5, 4) for g in (16, 32, 64, 128, 512)
            ]
            if a.sweep:
                settings = [
                    (e, g, b, rb, w)
                    for e, g in ((5, 32), (5, 512), (4, 32))
                    for b, rb, w in (
                        (512, 1024, 4),
                        (1024, 1024, 4),
                        (1024, 2048, 8),
                        (2048, 2048, 8),
                    )
                ]
            for e, g, b, rb, w in settings:
                key = f"e{e}g{g}b{b}r{rb}w{w}"
                misses = []
                fn = partial(
                    tcx.guarded,
                    c.y,
                    c.weights,
                    e,
                    g,
                    transfer,
                    base,
                    b=b,
                    rb=rb,
                    warps=w,
                    rw=4 if rb <= 1024 else 8,
                )
                obj = row["settings"][key] = dict(wire=tcx.wire(e, g), miss=misses)
                est = fn(stats=misses, res=obj)
                mismatch = int((est.view(torch.int16) != gold.view(torch.int16)).sum())
                obj["mismatch"] = mismatch
                assert mismatch == 0, (key, mismatch)
                u = tcx.send(c.y, c.weights, e, g, b, w)
                payload, failed = independent(c.out, e, g)
                obj["local_overflow"] = failed
                obj["byte_diff"] = int((payload != u[:-256]).sum())
                assert failed == int(u[-256]) and obj["byte_diff"] == 0
                if not misses[0]:
                    local = tcx.receive(u, u.clone(), e, g)
                    assert torch.equal(local, c.out)
                ops[key] = fn
            row["bench"] = measure(ops, a.repeats)
            if a.trace:
                row["trace"] = {
                    n: diagnose(rank, ops[n], str(j))
                    for j, n in enumerate(
                        ("bf16", "e2m7", "e5g32b512r1024w4", "e4g32b512r1024w4")
                    )
                }
            rows["cases"].append(row)
            target.write_text(json.dumps(rows))
            print(
                "RESULT",
                rank,
                ch,
                [(n, round(v["ms"], 4)) for n, v in row["bench"].items()],
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    cli = m.arguments()
    cli.add_argument("--trace", action="store_true")
    cli.add_argument("--sweep", action="store_true")
    torch.multiprocessing.spawn(worker, args=(cli.parse_args(),), nprocs=2, join=True)
