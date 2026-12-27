"""Separate cost of the partitioner from changes to locality after the partition."""

from functools import partial
import torch
import micro as m
import down_store
import candidate
import fanout
import order
from reference import compare


def one(c, a):
    cases = {
        "vendor": (c.inv.flatten(), c.routes),
        "stable": order.sort(c.ids, 256, 1)[:2],
        "atomic": order.sort(c.ids, 1024, 4, False)[:2],
    }

    def prep(inv):
        return fanout.expand(c.codes, c.scales, inv, 1, 512, 1)

    def gate(inv):
        return candidate.activation(
            c, *prep(inv), c.counts, torch.bfloat16, "dual_flow"
        )

    def output(routes, q, s):
        return down_store.launch(c, q, s, routes, c.counts)

    def chain(inv, routes):
        return m.reduce(c, output(routes, *gate(inv)))

    fs = {}
    stats = {}
    for tag, (inv, routes) in cases.items():
        q, s = gate(inv)
        y = output(routes, q, s)
        assert torch.equal(y, c.y)
        j = inv[c.routes.long()].long()
        assert torch.equal(q[j], c.q) and torch.equal(s[j], c.s)
        mapped = routes.long() // 8
        delta = (mapped[1:] - mapped[:-1]).abs()
        stats[tag] = dict(
            decreasing=int((mapped[1:] < mapped[:-1]).sum()),
            median_gap=int(delta.median()),
            mean_gap=float(delta.float().mean()),
            l2=compare(y, c.y),
        )
        fs[tag + "_expand"] = partial(prep, inv)
        fs[tag + "_gate"] = partial(gate, inv)
        fs[tag + "_scatter"] = partial(output, routes, q, s)
        fs[tag + "_full"] = partial(chain, inv, routes)
    raw = m.paired(fs, a.repeats)
    print("RESULT", c.layer, {k: round(d["ms"], 4) for k, d in raw.items()})
    return dict(**m.describe(c), stats=stats, times=raw)


if __name__ == "__main__":
    args = m.arguments().parse_args()
    rows = []
    for ch in args.chunks.split(","):
        case = m.setup(m.prepare(m.load(args.rank, int(ch))))
        rows.append(one(case, args))
        m.dump(rows)
        del case
