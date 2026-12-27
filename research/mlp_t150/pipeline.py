"""Compare the actual runtime candidate, including all routing work after TopK."""

import torch
import candidate as dev
from micro import (
    arguments,
    setup,
    prepare,
    load,
    dump,
    paired,
    describe,
    chain,
    reduce,
    graph,
    ixf,
)
from reference import compare, verify


def invoke(c, variant, gate_mode=0):
    return reduce(
        c,
        dev.products(
            c,
            c.codes,
            c.scales,
            c.ids,
            ixf.moe_compute_token_index,
            torch.bfloat16,
            variant,
            gate_mode=gate_mode,
        ),
    )


def measure(c, variant, check, contract=False):
    inv, routes, cnt, x, xs, q, s, y = dev.products(
        c,
        c.codes,
        c.scales,
        c.ids,
        ixf.moe_compute_token_index,
        torch.bfloat16,
        variant,
        debug=True,
    )
    assert torch.equal(cnt.flatten(), c.counts.flatten())
    r = inv.flatten().long()[c.routes.long()]
    assert torch.equal(routes.long()[r], c.routes.long())
    assert torch.equal(x[r], c.ec) and torch.equal(xs.flatten()[r], c.es.flatten())
    q = q[r]
    s = s[r]
    result = reduce(c, y)
    g, z = graph(lambda: invoke(c, variant))
    g.replay()
    assert torch.equal(result, z)
    exact = [
        torch.equal(a, b) for a, b in ((q, c.q), (s, c.s), (y, c.y), (result, c.out))
    ]
    out = dict(bitwise=exact, deviation=compare(result, c.out))
    if not contract and not all(exact):
        raise ValueError((variant, exact, out["deviation"]))
    if check:
        out["reference"] = verify(c, variant=(q, s, y, result))
    return out


def main():
    p = arguments()
    p.add_argument("--variants", default="wide,square")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--counters", action="store_true")
    args = p.parse_args()
    rows = []
    for scenario in args.scenarios.split(","):
        for ci in args.chunks.split(","):
            c = setup(prepare(load(args.rank, int(ci), scenario)))
            row = describe(c)
            variants = args.variants.split(",")
            row["checks"] = {v: measure(c, v, args.verify) for v in variants}
            if args.counters:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                out = invoke(c, variants[0])
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                assert torch.equal(out, c.out)
            else:
                fns = dict(frozen=lambda c=c: chain(c))
                for v in variants:
                    fns[v] = lambda v=v, c=c: invoke(c, v)
                b = row["timings"] = paired(fns, args.repeats, args.inner)
                print(
                    "RESULT",
                    args.rank,
                    c.layer,
                    scenario,
                    {k: round(v["ms"], 5) for k, v in b.items()},
                    "exact",
                    all(all(x["bitwise"]) for x in row["checks"].values()),
                )
                del fns
            rows.append(row)
            dump(rows)
            del c


if __name__ == "__main__":
    with torch.inference_mode():
        main()
