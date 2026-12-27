"""Is the critical path sum or maximum of the matrix work and transmission?
Measure independent full jobs first, then stripe-only and true overlap variants."""

from datetime import timedelta
from functools import partial
from pathlib import Path
import json
import torch
import torch.distributed as dist
import seq_joint as j
import seq_down as sd
import seq_path as sp
import seq_push as push
import seq_interleave as si
from peer_combine import Pair
from seg_tp import measure, diagnose
import order
import micro as m


def prepare(c, rank):
    sp.mirror.clear()
    a, b = sp.buffers(c, 0, rank, dist.group.WORLD)
    assert torch.equal(a[-1], b[-1])
    selected = c.ids.view(2, 4096, 8)[rank]
    _, ix, _, (_, dp) = order.sort(selected, 256, 1, True, 1, True, False)
    _, _, _, q, s, y, routes = sp.selected(
        c.codes, c.scales, c.ids, rank, a, b, True, True
    )
    assert torch.equal(routes, ix)
    w = c.weights.view(2, -1)[rank]
    return (q, a[2], b[2], s, a[3], ix, *dp), w, y


def down(args):
    y = torch.empty((32768, 2048), device=args[0].device, dtype=torch.bfloat16)
    j._joint_down[(383 * 8,)](
        *args[:6],
        y,
        *args[6:],
        128,
        256,
        64,
        4,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return y


def cases(args):
    if args.uneven and not args.specs:
        return [
            (w, g, t, 16)
            for w in (768, 1024, 1280, 1536, 1792)
            for g in (128,)
            for t in (0, 1)
        ]
    if args.specs:
        return [tuple(int(t) for t in t.split("_")) for t in args.specs.split(",")]
    widths = (1024, 512, 256)
    result = [(2048, 16, 0, 1)]
    for size in widths:
        for mode in (0, 1, 2):
            result.append((size, 64, mode, 1))
    if args.tune:
        result.extend(
            (size, g, 1, c)
            for g in (16, 32, 64, 128)
            for c in (1, 16)
            for size in (512, 1024)
        )
        result.extend((size, g, 3, 1) for g in (32, 64) for size in (512, 1024))
    return sorted(set(result))


def test(rank, pair, c, args):
    x, w, y = prepare(c, rank)
    ref = sd.combine(y, w)

    def ref0():
        return sd.combine(down(x), w)

    def ref1():
        return push.run(pair, down(x), w, "high", 512, 4)

    ops = dict(late=ref0, push=ref1)
    if args.uneven:
        import seq_uneven as proposal

        ops["pipe"] = partial(si.run, pair, x, w, 1024, 128, 1, 1, 16)
    else:
        proposal = si
    info = {}
    assert torch.equal(down(x).view(torch.int16), y.view(torch.int16))
    for spec in cases(args):
        tag = "_".join(map(str, spec))
        info[tag] = {}
        ops[tag] = partial(proposal.run, pair, x, w, *spec)
        out, t = ops[tag](info=info[tag], retain=True)
        err_y = int((t.view(torch.int16) != y.view(torch.int16)).sum())
        err_o = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
        print("CHECK", rank, tag, err_y, err_o, info[tag], flush=True)
        assert err_o == err_y == 0
    timings = measure(ops, args.repeats)
    for k, op in ops.items():
        result = op()
        assert torch.equal(result.view(torch.int16), ref.view(torch.int16)), k
    fastest = min(info, key=lambda k: timings[k]["ms"])
    row = dict(
        rank=rank,
        layer=c.layer,
        chunk=c.chunk,
        scenario=c.scenario,
        regs=info,
        bench=timings,
        bitwise=True,
        fastest=fastest,
    )
    if args.trace:
        row["trace"] = {n: diagnose(rank, ops[n], n) for n in ops}
    print(
        "SCORE",
        rank,
        c.layer,
        {k: round(v["ms"], 4) for k, v in timings.items()},
        flush=True,
    )
    return row


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/stripe.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        pair = Pair()
        rows = []
        for ch in map(int, args.chunks.split(",")):
            for case in args.conditions.split(","):
                rows.append(test(rank, pair, m.load(rank, ch, case), args))
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        pair.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--uneven", action="store_true")
    p.add_argument("--specs")
    p.add_argument("--conditions", default="real")
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
