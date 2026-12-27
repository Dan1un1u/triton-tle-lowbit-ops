from functools import partial
import torch
import micro as m
import candidate as cd
import tails as t
import order


def trial(c, index, a):
    gp, dp = order.sort(c.ids, 256, 1, True, 1, True)[-1]
    inv, ix, cnt, x, xs, q, s, y = cd.products(
        c,
        c.codes,
        c.scales,
        c.ids,
        m.ixf.moe_compute_token_index,
        torch.bfloat16,
        "dual_plan",
        debug=True,
    )
    row = m.describe(c)
    info = row["info"] = {}
    gates = {
        "original": partial(
            cd.activation, c, x, xs, cnt, torch.bfloat16, "dual_plan", gp
        )
    }
    downs = {
        "original": partial(
            cd.project_down, c, q, s, ix, cnt, torch.bfloat16, "dual_plan", dp
        )
    }
    for small, reverse in [(1, 0), (0, 1), (1, 1)]:
        name = str((small, reverse))
        result = info[name] = {}
        if not a.down:
            g = gates[name] = partial(t.gate, c, x, xs, gp, bool(small), bool(reverse))
            z, ss = g(res=result.setdefault("gate", {}))
            assert torch.equal(z, q) and torch.equal(ss, s)
        else:
            d = downs[name] = partial(
                t.down, c, q, s, ix, dp, bool(small), bool(reverse)
            )
            assert torch.equal(y, d(res=result.setdefault("down", {})))
    fns = downs if a.down else gates
    row["time"] = m.paired(fns, a.repeats)
    print(
        "RESULT",
        index,
        "down" if a.down else "gate",
        info,
        [(k, round(v["ms"], 5)) for k, v in row["time"].items()],
    )
    return row


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--down", action="store_true")
    a = p.parse_args()
    out = []
    for i in a.chunks.split(","):
        out.append(trial(m.setup(m.prepare(m.load(a.rank, int(i)))), i, a))
        m.dump(out)
