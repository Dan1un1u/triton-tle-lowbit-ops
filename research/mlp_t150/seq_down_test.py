"""Compare reducing the two K partitions before writing Down to memory."""

from datetime import timedelta
from pathlib import Path
from functools import partial
import json
import torch
import torch.distributed as dist
import micro as m
import seq_shard_test as st
import seq_shard as seq
import seq_down as sd
from tp_reference import float_reference
from seg_tp import allreduce, measure, diagnose
import tp_float as fp


def discrepancy(x, ref):
    err = x.float() - ref.float()
    ratio = err.norm(dim=-1) / ref.float().norm(dim=-1).clamp_min(1e-20)
    return dict(
        l2=float(err.norm() / ref.float().norm().clamp_min(1e-20)),
        peak=float(ratio.max()),
        changes=int((x != ref).sum()),
    )


def reference(y, w):
    w = w.view(4096, 8)
    v = y.view(4096, 8, 2048)
    result = torch.zeros((4096, 2048), device=w.device, dtype=torch.float32)
    for i in range(8):
        result = torch.addcmul(result, v[:, i, :].float(), w[:, i, None])
    return result.bfloat16()


def one(rank, ch, a):
    items = [m.prepare(m.load(i, ch)) for i in range(2)]
    for c in items:
        c.plan = st.ds.split(c.counts, 256)
        c.q, c.s, c.y = st.full(c)
    h, res = st.split(*items, rank)
    c = items[rank]
    gold = allreduce(m.reduce(c, c.y))

    def normal():
        return fp.run(st.full(c)[-1], c.weights, 2, 32, lambda v: allreduce(v.clone()))

    def orig():
        return allreduce(m.reduce(c, st.full(c)[-1]))

    def serial():
        return sd.combine(seq.down(h, *seq.gate(h)), h.weights, True)

    def calc(fn):
        return sd.combine(fn(h, *seq.gate(h)), h.weights, True)

    res.update(layer=c.layer, chunk=ch, restore={}, products={})
    for dtype in ("split", "bf16", "fp32"):
        out = h.y
        if dtype != "split":
            out = sd.down(h, h.q, h.s, pre=dtype == "bf16")
            ref = h.y[:32768].float() + h.y[32768:].float()
            if dtype == "bf16":
                ref = ref.bfloat16()
            assert torch.equal(out, ref)
            expected = seq.gather(reference(ref, h.weights))
        else:
            expected = gold
        for pack in (False, True):
            ref = expected if not pack else float_reference(expected, 2, 32).bfloat16()
            z = sd.combine(out, h.weights, pack)
            ck = discrepancy(z, ref)
            assert ck["l2"] < 0.01, (dtype, pack, ck)
            res["restore"][dtype + str(int(pack))] = dict(
                implementation=ck, delta=discrepancy(z, gold)
            )
    options = {
        "orig": orig,
        "ep2_clone": normal,
        "exact_core_e2": serial,
        "split_down": partial(seq.down, h, h.q, h.s),
    }
    for m0, n, w, s in (
        (256, 256, 16, 2),
        (256, 128, 8, 2),
        (256, 128, 8, 1),
        (256, 256, 16, 1),
        (128, 256, 8, 2),
        (128, 128, 4, 2),
    ):
        base = st.ds.split(h.counts, m0)
        key = f"m{m0}n{n}w{w}s{s}"

        def k(c, q, x, *, base=base, m0=m0, n=n, w=w, s=s, pre=True, res=None):
            current = c.plan
            c.plan = base
            try:
                return sd.down(c, q, x, m0, n, w, s, pre, res)
            finally:
                c.plan = current

        meta = res["products"][key] = {}
        y = k(h, h.q, h.s, res=meta)
        assert torch.equal(y, (h.y[:32768].float() + h.y[32768:].float()).bfloat16())
        options[key] = partial(k, h, h.q, h.s)
        options["full_" + key] = partial(calc, k)
        if n == 256 and w == 16 and s == 2:
            options["f32"] = partial(calc, partial(k, pre=False))
            options["merge_split"] = partial(sd.combine, h.y, h.weights)
            options["merge_early"] = partial(sd.combine, y, h.weights)
    res["bench"] = measure(options, a.repeats)
    if a.trace:
        res["trace"] = {
            k: diagnose(rank, options[k], str(i))
            for i, k in enumerate(
                (
                    "ep2_clone",
                    "exact_core_e2",
                    "full_m256n256w16s2",
                    "full_m128n256w8s2",
                )
            )
        }
    return res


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
        rows = []
        for ch in a.chunks.split(","):
            rc = one(rank, int(ch), a)
            rows.append(rc)
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows))
            print(
                "EARLY",
                rank,
                ch,
                {k: round(v["ms"], 4) for k, v in rc["bench"].items()},
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    cli = m.arguments()
    cli.add_argument("--trace", action="store_true")
    torch.multiprocessing.spawn(worker, args=(cli.parse_args(),), nprocs=2, join=True)
