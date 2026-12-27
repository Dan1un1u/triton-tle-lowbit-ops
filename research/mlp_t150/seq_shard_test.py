"""Can token partition pay back reading and duplicating the opposite W8A8 weights?"""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
import micro as m
import mlp_kernels as mk
import down_store as ds
import tp_float as fp
import seq_shard as seq
from seg_tp import allreduce, measure, diagnose


def full(c):
    q, s = mk.twin_launch(
        c.ec,
        c.es,
        c.counts,
        (c.w13_weight, c.w13_weight_scale),
        3,
        256,
        128,
        8,
        2,
        plan=c.plan,
        precise=2,
    )
    y = ds.launch(c, q, s, c.routes, c.counts, 256, 256, 64, 16, 2, plan=c.plan)
    return q, s, y


def split(left, right, rank):
    assert all(
        torch.equal(getattr(left, k), getattr(right, k))
        for k in ("codes", "scales", "ids", "weights")
    )
    sl = slice(rank * 4096, (rank + 1) * 4096)
    wh = slice(rank * 32768, (rank + 1) * 32768)
    ids = left.ids[sl].reshape(-1).long()
    index = ids.argsort(stable=True)
    sizes = torch.bincount(ids, minlength=128).int()
    v = index // 8
    # Direct routing is deliberately untimed in both arms. Include a
    # separate comparison of the necessary transfer (all-gather).
    both = SimpleNamespace(
        counts=sizes,
        ec=left.codes[sl][v],
        es=left.scales[sl][v],
        weights=left.weights[sl].contiguous(),
        routes=torch.cat([index, 32768 + index]).int(),
    )
    both.plan = ds.split(sizes, 256)
    for k in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        a, b = getattr(left, k), getattr(right, k)
        assert (
            a.shape[0] == b.shape[0] == 128 and a.is_contiguous() and b.is_contiguous()
        )
        setattr(both, k, torch.cat([a, b]))
    res = {}
    q, s = seq.gate(both, res=res)
    y = seq.down(both, q, s, res=res)
    z = seq.merge(y, both.weights)
    for i, c in enumerate((left, right)):
        order = c.inv.flatten()[wh].long()[index]
        for name, t, u in [
            ("activation", q, c.q[order]),
            ("scale", s, c.s[order]),
            ("output", y, c.y[wh]),
        ]:
            val = t[32768 * i : 32768 * (i + 1)]
            assert torch.equal(val.view(torch.uint8), u.view(torch.uint8)), (
                rank,
                i,
                name,
                (val != u).sum().item(),
            )
    final = seq.gather(z)
    local = left if rank == 0 else right
    gold = allreduce(m.reduce(local, local.y))
    diff = int((final.view(torch.int16) != gold.view(torch.int16)).sum())
    assert diff == 0, diff

    def tile(cnt):
        return int(torch.sum((cnt + 127) // 128) * 128)

    res.update(tile_full=tile(local.counts), tile_split=2 * tile(sizes), mismatch=diff)
    both.q, both.s, both.y, both.z = q, s, y, z
    return both, res


def case(rank, ch, a):
    x = [m.prepare(m.load(i, ch)) for i in range(2)]
    for c in x:
        c.plan = ds.split(c.counts, 256)
        c.q, c.s, c.y = full(c)
    half, run = split(*x, rank)
    c = x[rank]

    def pair(y):
        return seq.gather(seq.merge(y, half.weights))

    def seq_all():
        return pair(seq.down(half, *seq.gate(half)))

    def dist_sum(y):
        return allreduce(m.reduce(c, y))

    def compressed(y):
        return fp.run(y, c.weights, 2, 32, lambda v: allreduce(v.clone()))

    def tensor_all():
        return dist_sum(full(c)[-1])

    def tensor_ep2():
        return compressed(full(c)[-1])

    q = seq_all()
    assert torch.equal(q.view(torch.int16), tensor_all().view(torch.int16))
    run.update(
        chunk=ch,
        layer=c.layer,
        bench=measure(
            dict(
                tensor=tensor_all,
                sharded=seq_all,
                ep2_clone=tensor_ep2,
                tensor_end=lambda: dist_sum(c.y),
                sharded_end=lambda: pair(half.y),
                ag=lambda: seq.gather(half.z),
                seq_core=lambda: seq.down(half, *seq.gate(half)),
                tensor_core=lambda: full(c)[-1],
                seq_local=lambda: seq.merge(half.y, half.weights),
                tensor_local=lambda: m.reduce(c, c.y),
            ),
            a.repeats,
        ),
    )
    if a.trace:
        run["trace"] = {
            k: diagnose(rank, op, str(j))
            for j, (k, op) in enumerate(
                [
                    ("tensor", tensor_all),
                    ("sharded", seq_all),
                    ("ep2_clone", tensor_ep2),
                ]
            )
        }
    return run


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
        items = []
        for c in a.chunks.split(","):
            x = case(rank, int(c), a)
            items.append(x)
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(items))
            print("SEQ", rank, c, {k: round(v["ms"], 4) for k, v in x["bench"].items()})
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    cli = m.arguments()
    cli.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(worker, args=(cli.parse_args(),), nprocs=2, join=True)
