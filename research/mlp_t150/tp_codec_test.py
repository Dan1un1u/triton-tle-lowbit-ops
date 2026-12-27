"""TP diagnostics on genuine two-rank routed outputs. Include all converts."""

from datetime import timedelta
from pathlib import Path
import json
import torch
import torch.distributed as dist
from functools import partial

import micro as m
import tp_codec as tc
from seg_tp import measure, allreduce, diagnose
import reference as ref


def contract(x, f, g):
    u = x.float().reshape(-1, g)
    if f in (8, 9):
        q, s = ref.quant(u)
        multiplier = u.abs().amax(1) if f == 9 else s
        return (q.float() * multiplier[:, None]).reshape(x.shape)
    # Reject exponent distances >=15 using the biased exponent of the row maximum.
    e = u.abs().view(torch.int32) >> 23
    return torch.where((e > 0) & ((e.amax(1, True) - e) < 15), u, 0.0).reshape(x.shape)


def assess(fn, c, original, expected):
    out = fn()
    assert torch.isfinite(out).all()
    p = (out.float() - original.float()).norm(dim=1)
    q = original.float().norm(dim=1)
    r = p / q.clamp_min(1.0e-30)
    return dict(
        l2=ref.compare(out, original),
        max_row=float(r.max()),
        worst=int(r.argmax()),
        reference=ref.compare(out, expected),
        codes_changed=int((out != original).sum()),
        torch_mismatch=int((out != expected).sum()),
    )


def worker(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/codec.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=150),
    )
    rows = []
    try:

        def collective(x):
            return allreduce(x.clone())

        if a.modular:
            tc.check_bytes(rank, torch.device("cuda", rank), collective)
            print("CHECK", rank, "bytes", flush=True)
        for k in a.chunks.split(","):
            c = m.setup(m.prepare(m.load(rank, int(k))))

            def local():
                return m.reduce(c, c.y)

            expected = allreduce(local())
            ops = {"base": lambda: allreduce(local())}
            row = dict(chunk=int(k), rank=rank, accuracy={})
            configs = [
                (12, 64),
                (12, 128),
                (12, 256),
                (12, 512),
                (8, 16),
                (8, 32),
                (8, 64),
                (8, 128),
                (8, 256),
            ]
            if a.half:
                configs = [
                    (9, 4),
                    (9, 8),
                    (9, 16),
                    (9, 32),
                    (9, 64),
                    (12, 256),
                    (12, 512),
                    (12, 1024),
                ]
            for f, g in configs:
                if a.modular and (f, g) not in ((9, 8), (9, 16), (12, 512)):
                    continue
                orig = contract(c.out, f, g)
                gold = allreduce(orig)
                if f == 9:
                    gold = gold * (1.0 / 127.0)
                gold = gold.bfloat16()
                for block, warps in (
                    [(512, 4), (1024, 4), (1024, 8), (2048, 8)]
                    if a.sweep
                    else [(512, 4)]
                ):
                    if block < g:
                        continue
                    name = str((f, g, block, warps))
                    op = ops[name] = partial(
                        tc.apply, c.y, c.weights, f, g, block, warps
                    )
                    if a.modular:

                        def intercepted(y, w, f, g, collective, block, warps):
                            return tc.compressed_sum(
                                y, w, f, g, collective, block, warps
                            )

                        name2 = name + "_sum"
                        ops[name2] = partial(
                            intercepted, c.y, c.weights, f, g, collective, block, warps
                        )
                        row["accuracy"][name2] = assess(ops[name2], c, expected, gold)
                        diff = (op() != ops[name2]()).sum().to(torch.int32)
                        print(
                            "CHECK",
                            rank,
                            k,
                            name,
                            int(diff),
                            row["accuracy"][name2],
                            flush=True,
                        )
                        dist.all_reduce(diff)
                        assert int(diff) == 0, (
                            rank,
                            k,
                            name,
                            "logical exchange differs",
                            int(diff),
                        )
                    row["accuracy"][name] = assess(op, c, expected, gold)
                    assert row["accuracy"][name]["reference"] < 0.01, (
                        rank,
                        k,
                        name,
                        row["accuracy"][name],
                    )
            row["bench"] = measure(ops, a.repeats)
            print(
                "RESULT",
                rank,
                k,
                "base",
                row["bench"]["base"]["ms"],
                sorted(
                    (
                        round(x["ms"], 4),
                        name,
                        round(100 * row["accuracy"][name]["l2"], 5),
                    )
                    for name, x in row["bench"].items()
                    if name != "base"
                )[:4],
            )
            if a.trace:
                row["trace"] = {
                    key: diagnose(rank, ops[key], str(i))
                    for i, key in enumerate(
                        ["base", str((9, 8, 1024, 4)), str((12, 512, 512, 4))]
                        if a.half and a.sweep
                        else ["base", str((8, 64, 512, 4)), str((12, 128, 512, 4))]
                    )
                }
            rows.append(row)
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--modular", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--half", action="store_true")
    a = p.parse_args()
    torch.multiprocessing.spawn(worker, args=(a,), nprocs=2, join=True)
