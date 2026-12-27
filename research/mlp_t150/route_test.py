from functools import partial
import torch
from micro import (
    arguments,
    load,
    prepare,
    setup,
    paired,
    describe,
    dump,
    expand,
    reduce,
)
from reference import compare
import routing


def main():
    p = arguments()
    options = p.parse_args()
    out = []
    for chunk in options.chunks.split(","):
        c = setup(prepare(load(options.rank, int(chunk))))
        ops = {"expand": lambda c=c: expand(c), "reduce": lambda c=c: reduce(c, c.y)}
        checks = {}
        for bm, warps, word, r, w in [
            (1, 1, 4, "", ""),
            (2, 2, 4, "", ""),
            (4, 2, 4, "", ""),
            (8, 4, 4, "", ""),
            (16, 4, 4, "", ""),
            (32, 8, 4, "", ""),
            (16, 8, 4, "", ""),
            (16, 4, 4, "", ".cg"),
            (16, 4, 4, ".cg", ".cg"),
            (16, 4, 2, "", ".cg"),
            (16, 4, 1, "", ".cg"),
            (16, 4, 1, "", ""),
            (8, 2, 4, "", ".cg"),
            (32, 4, 4, "", ".cg"),
            (8, 4, 4, ".ca", ".cg"),
        ]:
            key = f"e{bm}w{warps}b{word}r{r}w{w}"
            f = partial(
                routing.expand, c.codes, c.scales, c.routes, bm, warps, word, r, w
            )
            a, b = f()
            assert torch.equal(a, c.ec) and torch.equal(b, c.es)
            ops[key] = f
        for bm, bn, warps, fused, pair, read in [
            (1, 256, 1, True, False, ""),
            (1, 256, 1, False, False, ""),
            (1, 256, 1, True, True, ""),
            (1, 512, 2, True, False, ""),
            (1, 1024, 4, True, False, ""),
            (1, 2048, 4, True, False, ""),
            (4, 256, 4, True, False, ""),
            (1, 1024, 4, True, False, ".cg"),
        ]:
            key = f"r{bm}n{bn}w{warps}f{int(fused)}p{int(pair)}{read}"
            f = partial(routing.merge, c.y, c.weights, bm, bn, warps, fused, pair, read)
            a = f()
            checks[key] = dict(
                mismatches=int((a != c.out).sum().item()), l2=compare(a, c.out)
            )
            ops[key] = f
        vals = paired(ops, options.repeats)
        print("RESULT", c.layer, {k: round(x["ms"], 4) for k, x in vals.items()})
        print("CHECK", c.layer, {k: x["mismatches"] for k, x in checks.items()})
        out.append(dict(**describe(c), timings=vals, checks=checks))
        dump(out)
        del c, ops


if __name__ == "__main__":
    with torch.inference_mode():
        main()
