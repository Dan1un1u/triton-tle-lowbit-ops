import torch
import micro as m
import candidate
import gather
from functools import partial


def current(c):
    return candidate.activation(c, *m.expand(c), c.counts, torch.bfloat16, "dual_wide")


def main():
    p = m.arguments()
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--counters", action="store_true")
    opts = p.parse_args()
    configs = [
        (256, 64, 8, 2, "", True, False),
        (256, 64, 8, 2, ".ca", True, False),
        (256, 64, 8, 2, ".cg", True, False),
        (256, 64, 8, 2, "", False, False),
        (256, 64, 8, 2, "", True, True),
        (128, 64, 8, 2, "", True, False),
        (128, 64, 4, 2, "", True, False),
        (128, 64, 8, 3, "", True, False),
        (256, 128, 8, 1, "", True, False),
        (128, 128, 8, 1, "", True, False),
        (256, 64, 8, 1, "", True, False),
    ]
    rows = []
    for ch in opts.chunks.split(","):
        c = m.setup(m.prepare(m.load(opts.rank, int(ch))))
        r = m.describe(c)
        fns = {"expanded": partial(current, c)}
        resources = r["resources"] = {}
        for config in configs if opts.sweep else configs[:1]:
            name = str(config)
            fn = fns[name] = partial(
                gather.gathered, c, *config, res=resources.setdefault(name, {})
            )
            a, b = fn()
            assert torch.equal(a, c.q) and torch.equal(b, c.s), (name, r["layer"])
        vals = r["timings"] = m.paired(fns, opts.repeats)
        print("RESULT", r["layer"], {k: round(x["ms"], 4) for k, x in vals.items()})
        rows.append(r)
        m.dump(rows)
        if opts.counters:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            current(c)
            gather.gathered(c)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return


if __name__ == "__main__":
    main()
