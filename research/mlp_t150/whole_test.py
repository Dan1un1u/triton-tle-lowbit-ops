from functools import partial
import torch
import candidate
import mlp_kernels as mk
import micro as m
from whole import launch


def main():
    p = m.arguments()
    p.add_argument("--pack", action="store_true")
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    vals = []
    for ch in a.chunks.split(","):
        c = m.setup(m.prepare(m.load(a.rank, int(ch))))
        w = mk.pair_weights(c)[0] if a.pack else c.w13_weight
        res = {}
        fns = {
            "dual": partial(
                candidate.activation,
                c,
                c.ec,
                c.es,
                c.counts,
                torch.bfloat16,
                "dual_wide",
            )
        }
        for cfg in [
            (128, 64, 16, 1),
            (128, 64, 16, 2),
            (64, 64, 8, 1),
            (64, 64, 8, 2),
            (128, 64, 8, 1),
            (128, 64, 8, 2),
            (256, 64, 16, 1),
            (256, 64, 16, 2),
        ]:
            k = str(cfg)
            r = res[k] = {}
            fn = partial(launch, c, w, *cfg, a.pack, r)
            try:
                y, s = fn()
            except Exception as e:
                if type(e).__name__ != "OutOfResources":
                    raise
                r.update(failure=type(e).__name__, detail=str(e)[:140])
                continue
            assert torch.equal(y, c.q) and torch.equal(s, c.s), k
            fns[k] = fn
            print("CHECK", k, r)
        b = m.paired(fns, a.repeats)
        print("RESULT", ch, [(k, round(v["ms"], 4)) for k, v in b.items()])
        vals.append(
            dict(**m.describe(c), paired_layout=a.pack, resources=res, timings=b)
        )
        m.dump(vals)
        if a.counters:
            best = min([(v["ms"], k) for k, v in b.items() if k != "dual"])[1]
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            fns["dual"]()
            fns[best]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return


if __name__ == "__main__":
    main()
