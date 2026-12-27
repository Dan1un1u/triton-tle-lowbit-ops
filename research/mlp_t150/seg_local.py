"""Validate the local projection and route reduction before enabling TP overlap."""

import torch
from micro import arguments, load, prepare, setup, paired, describe, dump, ixf, reduce
from candidate import project_down
from segments import pipeline
from reference import compare


def main():
    p = arguments()
    args = p.parse_args()
    rows = []
    for i in args.chunks.split(","):
        c = setup(prepare(load(args.rank, int(i))))

        def base(c=c):
            return reduce(
                c,
                project_down(
                    c, c.q, c.s, c.routes, c.counts, torch.bfloat16, "dual_wide"
                ),
            )

        fns = {"wide": base}
        for n in (1, 2, 4, 8):
            fns[str(n)] = lambda n=n, c=c: pipeline(
                c, c.q, c.s, c.routes, c.counts, c.weights, ixf, lambda x: x, n
            )
        matches = {k: torch.equal(f(), c.out) for k, f in fns.items()}
        print("CHECK", c.layer, matches)
        if not all(matches.values()):
            raise AssertionError({k: compare(f(), c.out) for k, f in fns.items()})
        times = paired(fns, args.repeats)
        print("RESULT", c.layer, {k: round(x["ms"], 5) for k, x in times.items()})
        rows.append(dict(**describe(c), matches=matches, timings=times))
        dump(rows)
        del fns, base, c


if __name__ == "__main__":
    with torch.inference_mode():
        main()
