"""Probe TP without mirrors. Time from SwiGLU codes to the two-die sum."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json
import torch
import torch.distributed as dist
import micro as m
import candidate
import order
import tp_concurrent as sp
import tp_float as tf
import down_store as ds
from seg_tp import diagnose, measure
from peer_combine import Pair


def clone_sum(b):
    x = b.clone()
    dist.all_reduce(x)
    return x


def prepare(c):
    _, r, counts, _, _, q, s, y = candidate.products(
        c,
        c.codes,
        c.scales,
        c.ids,
        None,
        torch.bfloat16,
        "dual_square",
        debug=True,
        gate_mode=2,
    )
    _, _, _, (_, plan) = order.sort(c.ids, 256, 1, True, 1, True, shared=True)
    down = partial(ds.launch, c, q, s, r, counts, 256, 256, 64, 16, 2, plan=plan)
    return (q, c.w2_weight, s, c.w2_weight_scale, r, *plan), c.weights, y, down


def trial(pair, c, a):
    rank = pair.rank
    x, w, raw, down = prepare(c)

    def reference():
        return tf.run(down(), w, 2, 32, clone_sum)

    want = reference()
    if a.more or a.staged:
        import tp_stripes

        if a.staged:
            import tp_staged

            aux = torch.cuda.Stream()

        ops = {"cols3": partial(sp.run, pair, x, w, (768, 512, 256, 64))}
        assert torch.equal(ops["cols3"]().view(torch.int16), want.view(torch.int16))
    else:
        ops = {"collective_copy": reference}
    info = {}
    for name in a.specs.split(","):
        cfg = tuple(map(int, name.split("_")))
        if len(cfg) == 1:
            cfg = (cfg[0], 2048 - cfg[0], 256, 16)
        if len(cfg) == 2:
            cfg = (*cfg, 256, 16)
        if a.staged:
            parts = name.split("_")
            opts = (
                (parts[0], *map(int, parts[1:]))
                if len(parts) > 1
                else (parts[0], 0, 16, 32)
            )
            ops[name] = partial(tp_staged.run, pair, x, w, opts, aux)
        elif a.more:
            parts = name.split("_")
            opts = (
                (parts[0], *map(int, parts[1:]))
                if len(parts) > 1
                else (parts[0], 256, 64, 32)
            )
            ops[name] = partial(tp_stripes.run, pair, x, w, opts)
        else:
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
        "TP_COLUMNS",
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
        init_method="file:///reports/tp_columns.init",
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
    p.add_argument(
        "--specs",
        default="1024,1280,1536,1792,768_512,1024_512,1536_512_128_16,1536_512_512_16",
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument(
        "--staged",
        action="store_true",
        help="--specs 44,332,2222,2222_1_16_32 for stripe counts and copy scheduling",
    )
    p.add_argument(
        "--more",
        action="store_true",
        help="--specs 332,3221,2222,22211; each digit stands for 256 columns",
    )
    torch.multiprocessing.spawn(main, args=(p.parse_args(),), nprocs=2, join=True)
