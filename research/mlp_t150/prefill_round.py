"""Does using a closer exponential in Gate epilogue perturb throughput?"""

from functools import partial

import torch
import micro as m
import candidate as cd
import down_store
import mlp_kernels as mk
import reference as ref


def test(c, a):
    plan = down_store.split(c.counts, 256)
    dp = down_store.split(c.counts, 128)

    def gate(precise, **kw):
        return mk.twin_launch(
            c.ec,
            c.es,
            c.counts,
            (c.w13_weight, c.w13_weight_scale),
            3,
            256,
            128,
            8,
            2,
            plan=plan,
            precise=precise,
            **kw,
        )

    def chain(precise):
        q, s = gate(precise)
        y = cd.project_down(
            c, q, s, c.routes, c.counts, torch.bfloat16, "dual_plan", dp
        )
        return m.reduce(c, y)

    attrs = {}
    legacy = gate(False, res=attrs.setdefault("original", {}))
    assert torch.equal(legacy[0], c.q) and torch.equal(legacy[1], c.s)
    q, s = gate(a.mode, res=attrs.setdefault("precise", {}))
    y = cd.project_down(c, q, s, c.routes, c.counts, torch.bfloat16, "dual_plan", dp)
    out = m.reduce(c, y)
    report = m.describe(c)
    report.update(
        mode=a.mode,
        resources=attrs,
        codes=int((q != c.q).sum()),
        scales=int((s != c.s).sum()),
        old_l2=ref.compare(out, c.out),
        old_swiglu=ref.compare(q.float() * s[:, None], c.q.float() * c.s[:, None]),
    )
    if a.verify:
        report["reference"] = ref.verify(c, variant=(q, s, y, out))
    if a.counters:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for f in [False, a.mode]:
            gate(f)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return report
    for name, fn in (("gate", gate), ("chain", chain)):
        result = m.paired(
            dict(old=partial(fn, False), precise=partial(fn, a.mode)), a.repeats
        )
        print(
            "RESULT",
            c.layer,
            name,
            attrs,
            [(k, round(v["ms"], 4)) for k, v in result.items()],
            report["codes"],
            report["scales"],
            report["old_l2"],
        )
        report[name] = result
    return report


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--mode", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--counters", action="store_true")
    args = p.parse_args()
    rows = []
    for i in args.chunks.split(","):
        for case in args.scenarios.split(","):
            rows.append(test(m.setup(m.prepare(m.load(args.rank, int(i), case))), args))
            m.dump(rows)
