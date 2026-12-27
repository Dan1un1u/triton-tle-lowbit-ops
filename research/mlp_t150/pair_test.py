"""Layout-only, two-stage fusion and single-CTA quantization on the same tensors."""

import torch
from micro import (
    arguments,
    setup,
    prepare,
    load,
    graph,
    paired,
    describe,
    dump,
    swiglu_int8,
    gate,
)
import mlp_kernels as mk
from reference import compare

TESTS = {
    "layout": (0, 256, 128, 8, 2),
    "split256": (1, 256, 128, 8, 2),
    "split128": (1, 128, 64, 8, 2),
    "joint64": (2, 64, 0, 4, 1),
    "joint128": (2, 128, 0, 8, 2),
    "joint128s1": (2, 128, 0, 8, 1),
    "joint256": (2, 256, 0, 8, 2),
    "pack256": (5, 256, 128, 8, 2),
    "dual256": (3, 256, 128, 8, 2),
    "dual128": (3, 128, 64, 8, 2),
    "dual64": (3, 64, 0, 4, 2),
    "dualjoint64": (4, 64, 0, 4, 2),
    "dualjoint128": (4, 128, 0, 8, 2),
}


def once(c, args):
    weights = mk.pair_weights(c)
    fns = {"frozen": lambda: swiglu_int8(gate(c))}
    res = {}
    for name in args.only.split(","):
        cfg = TESTS[name]
        r = res[name] = dict(config=cfg)

        def fn(cfg=cfg, r=r):
            if cfg[0] >= 3:
                w = weights if cfg[0] == 5 else (c.w13_weight, c.w13_weight_scale)
                return mk.twin_launch(c.ec, c.es, c.counts, w, *cfg, res=r)
            return mk.pair_launch(c.ec, c.es, c.counts, weights, *cfg, res=r)

        try:
            g, (q, s) = graph(fn)
        except Exception as e:
            if type(e).__name__ not in ("CompilationError", "OutOfResources"):
                raise
            r["error"] = str(e)[-580:]
            print("WARN", name, str(e)[-245:])
            continue
        r.update(codes=torch.equal(q, c.q), scales=torch.equal(s, c.s))
        if not (r["codes"] and r["scales"]):
            r.update(
                l2=compare(q.float() * s[:, None], c.q.float() * c.s[:, None]),
                mismatches=int((q != c.q).sum()),
                s_mismatches=int((s != c.s).sum()),
            )
        print("CHECK", name, r, flush=True)
        if args.counters:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            q, s = fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        fns[name] = fn
        del g, q, s
    if args.counters:
        return dict(resources=res)
    b = paired(fns, args.repeats, args.inner)
    print(
        "RESULT",
        c.rank,
        c.layer,
        {k: round(v["ms"], 5) for k, v in b.items()},
        flush=True,
    )
    return dict(resources=res, timings=b)


def main():
    p = arguments()
    p.add_argument("--only", default=",".join(TESTS))
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    rows = []
    for n in a.chunks.split(","):
        c = setup(prepare(load(a.rank, int(n))))
        rows.append(dict(**describe(c), **once(c, a)))
        dump(rows)
        del c


if __name__ == "__main__":
    with torch.inference_mode():
        main()
