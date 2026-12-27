"""Double-rank route-to-communication replay. No change to engine controls."""

import json
import torch
import torch.distributed as dist
from datetime import timedelta
from pathlib import Path
import micro as m
import seq_path as ss
import seq_down as sd
import seq_shard as seq
import seq_down_test as dt
import mlp_kernels as mk
import down_store as ds
from seg_tp import measure, allreduce, diagnose
import tp_float as fp
from tp_reference import float_reference
import order
import fanout


def tensor(c, debug=False):
    inv, routes, cnt, (gp, dp) = order.sort(c.ids, 256, 1, True, 1, True, True)
    x, s = fanout.expand(c.codes, c.scales, inv, 1, 512, 1)
    q, w = mk.twin_launch(
        x,
        s,
        cnt,
        (c.w13_weight, c.w13_weight_scale),
        3,
        256,
        128,
        8,
        2,
        plan=gp,
        precise=2,
    )
    y = ds.launch(c, q, w, routes, cnt, 256, 256, 64, 16, 2, plan=dp)
    if debug:
        return q, w, y, routes
    return fp.run(y, c.weights, 2, 32, lambda a: allreduce(a.clone()))


def case(rank, idx, ch, kind, a):
    c = m.load(rank, ch, kind)
    left, right = ss.buffers(c, idx, rank, dist.group.WORLD)

    def sharded(debug=False):
        y = ss.selected(c.codes, c.scales, c.ids, rank, left, right, debug, a.late)
        if debug:
            return y
        return sd.combine(y, c.weights.view(8192, 8).chunk(2)[rank])

    x, s, v, q, w, y, ix = sharded(True)
    weights = c.weights.view(8192, 8).chunk(2)[rank]
    row = dict(rank=rank, scenario=kind, chunk=ch, layer=c.layer)
    q0, w0, y0, ix0 = tensor(c, True)
    gold = allreduce(m.reduce(c, y0))
    idx0 = ix0.argsort().view(2, -1)
    ids = c.ids.view(2, -1)[rank]
    r = ids.argsort(stable=True)
    assert torch.equal(ix.long(), r)
    inp = c.codes.view(2, 4096, 2048)[rank]
    assert torch.equal(x, inp[r // 8])
    for val, full in [(q, q0[idx0]), (w, w0[idx0])]:
        gathered = seq.gather(full)
        p = gathered.reshape(2, 2, 32768, *full.shape[2:])[:, rank][:, r]
        assert torch.equal(p.reshape(val.shape), val)
    h = seq.gather(y0).view(2, 2, 32768, 2048)[:, rank]
    if a.late:
        import sys
        import importlib

        # Engine overlays export these two modules with the mlp_ prefix.
        for module in ("reference", "panel"):
            sys.modules.setdefault("mlp_" + module, importlib.import_module(module))
        import seq_panel

        assert torch.equal(left[3], right[3])
        torch.backends.cuda.matmul.allow_tf32 = False
        local, _, stats = seq_panel.reference(
            inp,
            c.scales.view(2, -1)[rank],
            c.ids.view(2, 4096, 8)[rank],
            weights,
            (x, s, v, q, w, y, ix),
            left,
            right,
            True,
        )
        row["independent"] = stats
        assert stats["pass_all"]
        v = seq.gather(local)
    else:
        expected = (h[0].float() + h[1].float()).bfloat16()
        assert torch.equal(y, expected)
        v = seq.gather(dt.reference(expected, weights))
    ref = float_reference(v, 2, 32).bfloat16()
    result = sharded()
    row["ref"] = dt.discrepancy(result, ref)
    row["drift"] = dt.discrepancy(result, gold)
    row["ep2"] = dt.discrepancy(tensor(c), gold)
    assert row["ref"]["l2"] < 0.01
    if kind == "real":
        ops = {"tensor": lambda: tensor(c), "sharded": sharded}
        row["bench"] = measure(ops, a.repeats)
        if a.trace:
            row["trace"] = {
                k: diagnose(rank, f, str(j)) for j, (k, f) in enumerate(ops.items())
            }
    return row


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
        results = []
        for ch in a.chunks.split(","):
            for name in (
                ("real", "skew", "tail", "uniform", "zero", "extreme")
                if a.stress
                else ("real",)
            ):
                ss.mirror.clear()
                row = case(rank, 0, int(ch), name, a)
                results.append(row)
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(results))
                print(
                    "RESULT",
                    rank,
                    ch,
                    name,
                    row["drift"],
                    {k: v["ms"] for k, v in row.get("bench", {}).items()},
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    cli = m.arguments()
    cli.add_argument("--trace", action="store_true")
    cli.add_argument("--stress", action="store_true")
    cli.add_argument("--late", action="store_true")
    torch.multiprocessing.spawn(worker, args=(cli.parse_args(),), nprocs=2, join=True)
