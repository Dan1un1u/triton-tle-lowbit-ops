"""Paired comparison. Same chips, inputs, routing and Gate/Up scheduling."""

import torch
from functools import partial
from micro import arguments, setup, prepare, load, describe, paired, dump, reduce
from reference import verify, quant, compare, exact_dot
import grouped
import candidate


def group_quant(z, g):
    q, s = quant(z.reshape(-1, g))
    return q.view(-1, 384), s.view(len(z), -1)


def project(x, w, s, sw):
    stride = 384 // s.shape[1]
    y = torch.zeros((len(x), w.shape[0]), device=x.device, dtype=torch.float32)
    for j, (a, b) in enumerate(zip(x.split(stride, 1), w.split(stride, 1))):
        y += exact_dot(a, b).float() * s[:, j : j + 1]
    return (y * sw.float().view(1, -1)).bfloat16()


def one(c, a):
    r = describe(c)
    checks = r["checks"] = {}
    resources = r["resources"] = {}
    current = partial(
        candidate.activation, c, c.ec, c.es, c.counts, torch.bfloat16, "dual_wide"
    )

    def chain():
        q, s = current()
        return reduce(c, grouped.down(c, q, s, 128))

    fns = dict(row=current, down=lambda: grouped.down(c, c.q, c.s, 128), total=chain)
    assert torch.equal(chain(), c.out)
    for g in (128, 64):
        gp = partial(grouped.gate, c, g, res=resources.setdefault("g" + str(g), {}))
        q, s = gp()
        gf = partial(
            grouped.down, c, q, s, g, res=resources.setdefault("d" + str(g), {})
        )
        d = gf()
        z = reduce(c, d)
        hidden = q.float() * s.repeat_interleave(g, 1)
        err = checks[g] = dict(
            activation=compare(hidden, c.q.float() * c.s[:, None]),
            down=compare(d, c.y),
            output=compare(z, c.out),
        )
        # Classify worst non-empty expert independently of aggregate result.
        y1 = d[c.routes.long()]
        y0 = c.y[c.routes.long()]
        diff = (y1.float() - y0.float()).square().sum(1)
        den = y0.float().square().sum(1)
        vals = []
        pos = 0
        for i, n in enumerate(c.sizes.flatten().tolist()):
            if n:
                vals.append(
                    (
                        float(
                            (
                                diff[pos : pos + n].sum()
                                / den[pos : pos + n].sum().clamp_min(1e-30)
                            ).sqrt()
                        ),
                        i,
                    )
                )
                pos += n
        err["worst_expert"] = max(vals)
        if a.verify:
            err["same_contract"] = verify(
                c,
                variant=(q, s, d, z),
                quantizer=partial(group_quant, g=g),
                dnproject=project,
                fail=False,
            )
        print(
            "CHECK",
            g,
            c.layer,
            err["output"],
            err["worst_expert"],
            err.get("same_contract", {}).get("relative_l2", {}),
        )
        fns[f"g{g}"] = gp
        fns[f"d{g}"] = gf
        fns[f"total{g}"] = lambda gp=gp, g=g: reduce(c, grouped.down(c, *gp(), g))
        if a.sweep:
            for bm, bn, bk, w in [
                (128, 128, 64, 4),
                (64, 256, 64, 4),
                (128, 256, g, 8),
                (128, 128, g, 4),
            ]:
                key = f"d{g}_{bm}x{bn}x{bk}"
                other = partial(
                    grouped.down,
                    c,
                    q,
                    s,
                    g,
                    bm,
                    bn,
                    bk,
                    w,
                    res=resources.setdefault(key, {}),
                )
                if not torch.equal(other(), d):
                    raise ValueError(key)
                fns[key] = other
    b = r["timings"] = paired(fns, a.repeats)
    print("RESULT", c.layer, {k: round(v["ms"], 4) for k, v in b.items()})
    return r


def main():
    p = arguments()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--sweep", action="store_true")
    a = p.parse_args()
    rows = []
    for i in a.chunks.split(","):
        c = setup(prepare(load(a.rank, int(i))))
        rows.append(one(c, a))
        dump(rows)
        del c


if __name__ == "__main__":
    with torch.inference_mode():
        main()
