"""Optimistic expert partition test. Charge all projection and on-wire merge
costs but not the extra global sorting, indexing or fan-out. The first test is
only intended to reject candidates. A winner requires a full on-line operator.
"""

from datetime import timedelta
from functools import partial
import json
from pathlib import Path
import torch
import torch.distributed as dist
import order
from peer_combine import Pair
from seg_tp import measure, diagnose
from seq_interleave_test import down
import seq_path
import seq_uneven
import seq_down
import expert_cut
from tp_reference import float_reference
import micro as m


def project(c, left, right, rows):
    ids = c.ids.reshape(-1).index_select(0, rows).contiguous()
    _, ix, _, (gp, dp) = order.sort(ids, 256, 1, True, 1, True, False)
    token = rows.index_select(0, ix.long()) // 8
    ec = c.codes.index_select(0, token)
    es = c.scales.index_select(0, token)
    return partial(
        seq_path.core, ec, es, ix, gp, dp, left, right, late=True, pipeline=True
    ), int(ids.unique().numel())


def reference(y, w, slots, packed):
    t = torch.zeros((8192, 2048), device=y.device, dtype=torch.float32)
    for j in range(8):
        ix = slots[:, j]
        v = y.index_select(0, ix.long().clamp_min(0)).float()
        t = t + torch.where(ix[:, None] >= 0, v, 0.0) * w[:, j, None]
    z = t.bfloat16().float()
    if packed:
        z = float_reference(z, 2, 32)
    dist.all_reduce(z)
    return z.bfloat16()


def test(rank, pair, c, a):
    seq_path.mirror.clear()
    left, right = seq_path.buffers(c, 0, rank, dist.group.WORLD)
    assert torch.equal(left[-1], right[-1])
    for t in (c.ids, c.codes, c.scales, c.weights):
        peer = t.clone()
        dist.broadcast(peer, src=0)
        assert torch.equal(t, peer)
    idx = torch.arange(65536, device=c.ids.device)
    ordered = idx[rank * 32768 : (rank + 1) * 32768]
    gt = (idx + c.ids.long().view(-1) * 65536).sort()[1][
        rank * 32768 : (rank + 1) * 32768
    ]
    cut = gt.sort()[0].contiguous()
    slots = torch.full((65536,), -1, device=idx.device, dtype=torch.int32)
    slots[cut] = torch.arange(32768, device=idx.device, dtype=torch.int32)
    slots = slots.view(8192, 8)
    base, ne0 = project(c, left, right, ordered)
    use, ne1 = project(c, left, right, cut)
    w = c.weights.view(8192, 8)
    wl = w.view(2, -1)[rank]
    y = down(base().args)
    other = [torch.empty_like(y), torch.empty_like(y)]
    dist.all_gather(other, y)
    wanted = torch.cat(other).index_select(0, cut)
    b = down(use().args)
    assert torch.equal(wanted.view(torch.int16), b.view(torch.int16))
    original = seq_down.combine(y, wl, False)
    funcs = {"wave": lambda: seq_uneven.best(pair, base().args, wl)}
    if a.timing:
        funcs.update(
            token_gate=base,
            cut_gate=use,
            token_all=lambda: down(base().args),
            cut_all=lambda: down(use().args),
        )
    refs = {}
    infos = {}
    tests = {}
    for packing in map(int, a.pack.split(",")):
        ref = reference(b, w, slots, packing)
        tag = "comp" if packing else "bf"
        refs[tag] = ref
        for split in a.widths.split(","):
            st, _, g = split.partition("x")
            widths = tuple(256 * int(k) for k in st)
            name = tag + "_" + split
            f = partial(
                lambda widths, g, p, **kw: expert_cut.execute(
                    pair, use().args, w, slots, widths, g, p, **kw
                ),
                widths,
                int(g or 128),
                bool(packing),
            )
            pred, out = f(retain=True, info=infos.setdefault(name, {}))
            assert torch.equal(out.view(torch.int16), wanted.view(torch.int16))

            def err(t):
                delta = pred.float() - t.float()
                return dict(
                    l2=float(delta.norm() / t.float().norm().clamp_min(1.0e-20)),
                    token=float(
                        (
                            delta.norm(dim=1) / t.float().norm(dim=1).clamp_min(1.0e-20)
                        ).max()
                    ),
                )

            info = infos[name]
            info.update(
                vs_pytorch=err(ref),
                vs_token_unpacked=err(original),
                different=int((pred != ref).sum()),
            )
            assert info["vs_pytorch"]["l2"] < 0.01, info
            print("CUT", rank, c.layer, name, info, flush=True)
            funcs[name] = f
            tests[name] = tag
    timings = measure(funcs, a.repeats)
    for key, tag in tests.items():
        v = funcs[key]()
        assert (
            float(
                (v.float() - refs[tag].float()).norm()
                / refs[tag].float().norm().clamp_min(1.0e-20)
            )
            < 1.0e-2
        )
        mate = v.clone()
        dist.broadcast(mate, src=1)
        assert torch.equal(mate, v)
    row = dict(
        rank=rank,
        layer=c.layer,
        chunk=c.chunk,
        scenario=c.scenario,
        experts=[ne0, ne1],
        bench=timings,
        cuts=infos,
    )
    print(
        "CUT_TIMES",
        rank,
        c.layer,
        {k: round(v["ms"], 4) for k, v in timings.items()},
        flush=True,
    )
    if a.trace:
        row["trace"] = {k: diagnose(rank, v, k) for k, v in funcs.items()}
    return row


def main(rank, a):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/cut.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        p = Pair()
        rows = []
        for ch in map(int, a.chunks.split(",")):
            for case in a.scenarios.split(","):
                rows.append(test(rank, p, m.load(rank, ch, case), a))
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
        p.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = m.arguments()
    ap.add_argument("--widths", default="53,44,332,2321,22211")
    ap.add_argument("--pack", default="1,0")
    ap.add_argument("--scenarios", default="real")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--timing", action="store_true")
    torch.multiprocessing.spawn(main, args=(ap.parse_args(),), nprocs=2, join=True)
