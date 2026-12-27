"""Count total time through input expansion, gather and activation."""

from functools import partial
import torch
import micro as m
import fanout
import candidate


def main():
    p = m.arguments()
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    report = []
    for chunk in a.chunks.split(","):
        c = m.setup(m.prepare(m.load(a.rank, int(chunk))))
        fns = {"gather": partial(m.expand, c)}
        resources = {}
        tests = [
            (1, 512, 1),
            (1, 512, 2),
            (1, 512, 4),
            (2, 512, 2),
            (2, 512, 4),
            (2, 512, 8),
            (4, 512, 4),
            (4, 512, 8),
            (1, 256, 1),
            (1, 256, 2),
            (1, 256, 4),
            (1, 128, 1),
            (2, 128, 1),
            (2, 256, 2),
            (4, 128, 2),
            (8, 128, 4),
        ]
        conf = [(*cfg, "", 8) for cfg in tests] + [
            (1, 512, 2, ".cg", 8),
            (1, 512, 2, "", 4),
            (1, 512, 2, "", 2),
            (1, 256, 1, ".cg", 8),
            (1, 256, 1, "", 4),
            (2, 512, 2, ".cg", 8),
        ]
        for cfg in conf:
            name = str(cfg)
            f = fns[name] = partial(
                fanout.expand,
                c.codes,
                c.scales,
                c.inv,
                *cfg,
                res=resources.setdefault(name, {}),
            )
            x, s = f()
            assert torch.equal(x, c.ec) and torch.equal(
                s.reshape(-1), c.es.reshape(-1)
            ), name
        v = m.paired(fns, a.repeats)
        best = sorted((z["ms"], k) for k, z in v.items() if k != "gather")[:4]

        def chain(fn):
            inv, routes, counts = m.route(c)
            if fn == "gather":
                x, s = m.tm.expand_expert_input(
                    c.codes, c.scales, routes.reshape(-1), 8
                )
            else:
                x, s = fanout.expand(
                    c.codes, c.scales, inv, *conf[list(fns).index(fn) - 1]
                )
            return candidate.activation(c, x, s, counts, torch.bfloat16, "dual_wide")

        g = {
            "gather": partial(chain, "gather"),
            **{k: partial(chain, k) for _, k in best},
        }
        for k, f in g.items():
            x, s = f()
            assert torch.equal(x, c.q) and torch.equal(s, c.s)
        vals = m.paired(g, a.repeats)
        print(
            "RESULT",
            chunk,
            v["gather"]["ms"],
            best,
            [(k, z["ms"]) for k, z in vals.items()],
        )
        report.append(dict(**m.describe(c), resources=resources, timings=v, full=vals))
        m.dump(report)
        if a.counters:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            fns["gather"]()
            fns[best[0][1]]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return


if __name__ == "__main__":
    main()
