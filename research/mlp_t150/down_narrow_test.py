"""Measure Down through the final merge and check compressed bytes independently."""

from functools import partial
import torch
import down_store
import down_narrow as dn
import micro as m
import reference as ref


def oracle(c, f, g):
    if f == 0:
        return c.y
    if f == 1:
        return ((c.y.view(torch.int16) >> 8) << 8).view(torch.bfloat16)
    if f == 8:
        u = c.y.float().reshape(-1, g)
        q, s = ref.quant(u)
        return (q.float() * s[:, None]).bfloat16().view_as(c.y)
    # Recompute the exponent window solely from the input scales.
    sx = torch.empty(65536, device=c.y.device)
    sx[c.routes.long()] = c.s.float().flatten()
    origin = ((sx.view(torch.int32) >> 23) - g).clamp(1, 239)
    v = c.y.view(torch.int16).int()
    offset = origin[:, None] * 128
    mag = ((v & 32767) - offset).clamp(0, 2047)
    return (
        (torch.where(mag == 0, 0, mag + offset) | (v & 32768))
        .short()
        .view(torch.bfloat16)
    )


def test(c, args):
    plan = down_store.split(c.counts, 128)

    def original():
        return down_store.launch(c, c.q, c.s, c.routes, c.counts, plan=plan)

    def full():
        return m.reduce(c, original())

    assert torch.equal(original(), c.y)
    specs = [
        (0, 1, 512),
        (1, 1, 512),
        (12, 5, 512),
        (8, 8, 512),
        (8, 16, 512),
        (8, 32, 512),
    ]
    if args.extra:
        specs = [
            (1, 1, 256),
            (12, 4, 256),
            (12, 6, 256),
            (8, 8, 256),
            (8, 16, 256),
            (8, 32, 256),
        ]
    if args.words:
        specs = [(0, 1, 512)] + [(1, g, 512) for g in (1, 2, 4, 8, 16)]
    if args.warps:
        specs = [
            (f, g, n)
            for f, g in ((0, 1), (1, 1), (12, 5), (8, 8), (8, 16))
            for n in (128, 256)
        ]
    report = m.describe(c)
    report.update(test={})
    fullops = {"original": full}
    pure = {"original": original}
    for f, g, n in specs:
        key = f"mode{f}_g{g}_n{n}"
        item = report["test"][key] = {}
        project = pure[key] = partial(
            dn.project, c, plan, f, g, n, warp_count=n // 16 if args.warps else None
        )
        o, a = project(res=item)
        merge = partial(dn.merge, c, o, a, f, g)
        y = merge(res=item)
        gold = m.reduce(c, oracle(c, f, g))
        item["old"] = ref.compare(y, c.out)
        item["same"] = ref.compare(y, gold)
        item["count"] = int((y != gold).sum())
        assert item["same"] < 0.01, (key, item)
        print("CHECK", key, item)

        def both(proj=project, f=f, g=g):
            return dn.merge(c, *proj(), f, g)

        fullops[key] = both
        del o, a, merge, gold, y
    if args.counters:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for f in fullops.values():
            f()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return report
    for field, ops in (("down", pure), ("chain", fullops)):
        report[field] = m.paired(ops, args.repeats)
        print(
            "RESULT",
            c.layer,
            field,
            [(k, round(x["ms"], 5)) for k, x in report[field].items()],
        )
    return report


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--warps", action="store_true")
    p.add_argument("--words", action="store_true")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--counters", action="store_true")
    args = p.parse_args()
    rows = []
    for k in args.chunks.split(","):
        c = m.setup(m.prepare(m.load(args.rank, int(k))))
        rows.append(test(c, args))
        m.dump(rows)
