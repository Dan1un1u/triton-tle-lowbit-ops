"""Matched FP32 scaling, exact scatter, row segment and full reduction on real traces."""

import micro as m
from functools import partial
import torch
import candidate
from down_store import apply


def main():
    p = m.arguments()
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    reports = []
    for ch in a.chunks.split(","):
        c = m.setup(m.prepare(m.load(a.rank, int(ch))))
        base = partial(
            candidate.project_down,
            c,
            c.q,
            c.s,
            c.routes,
            c.counts,
            torch.bfloat16,
            "dual_wide",
        )
        opts = {"wide": base}
        resources = {}
        test = [(128, 256, 64, 8, 1, True, False, "", 1, False)]
        if a.sweep:
            test += [
                (128, 256, 64, 8, 1, e, p, stream, unroll, first)
                for e, p, stream, unroll, first in [
                    (False, False, "", 1, False),
                    (True, True, "", 1, False),
                    (False, True, "", 1, False),
                    (True, True, ".cg", 1, False),
                    (True, False, ".cg", 1, False),
                    (True, False, "", 1, True),
                    (True, False, "", 2, False),
                    (True, False, "", 3, False),
                    (True, False, "", 6, False),
                    (True, True, "", 2, False),
                ]
            ]
            test += [
                (bm, bn, bk, w, s, True, False, "", 1, False)
                for bm, bn, bk, w, s in [
                    (128, 256, 64, 8, 2),
                    (128, 256, 64, 16, 2),
                    (128, 256, 64, 16, 1),
                    (128, 256, 128, 8, 1),
                    (128, 128, 128, 4, 1),
                    (256, 128, 64, 8, 1),
                    (128, 128, 64, 4, 1),
                    (64, 256, 64, 4, 1),
                    (128, 512, 64, 16, 1),
                ]
            ]
        for opt in test:
            key = str(opt)
            fn = opts[key] = partial(apply, c, *opt, res=resources.setdefault(key, {}))
            assert torch.equal(fn(), c.y), key
        vals = m.paired(opts, a.repeats)
        best = sorted((r["ms"], k) for k, r in vals.items())[:4]
        print("RESULT", ch, "wide", vals["wide"]["ms"], "best", best)
        merged = {
            k: lambda f=opts[k]: m.reduce(c, f())
            for k in ["wide"] + [v[1] for v in best]
        }
        total = m.paired(merged, a.repeats)
        print("RESULT", "sum", [(k, v["ms"]) for k, v in total.items()])
        reports.append(
            dict(rank=a.rank, chunk=ch, resources=resources, down=vals, total=total)
        )
        m.dump(reports)
        if a.counters:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            base()
            opts[best[0][1]]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return


if __name__ == "__main__":
    main()
