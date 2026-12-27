"""Separate scatter distance, tile order, reduction read layout and total time."""

from functools import partial
import torch
from micro import arguments, load, prepare, setup, paired, describe, dump, reduce
from candidate import project_down
from routing import down_band, merge


def test(c, opt):
    def orig():
        return project_down(
            c, c.q, c.s, c.routes, c.counts, torch.bfloat16, "dual_wide"
        )

    ops = {"wide": orig, "wide_total": lambda: reduce(c, orig())}
    comparisons = {}
    for band in [2048, 1024, 512, 256]:
        for scatter, swizzle in [(True, False), (True, True), (False, False)]:
            name = str(band) + (
                "-local" if not scatter else "-column" if swizzle else ""
            )
            a = partial(
                down_band, c, c.q, c.s, c.routes, c.counts, band, scatter, swizzle
            )
            b = partial(
                merge,
                w=c.weights,
                bm=1,
                bn=min(band, 1024),
                warps=min(band, 1024) // 256,
                stride=band,
                inv=None if scatter else c.inv,
            )
            got = a()
            expected = c.y if scatter else c.y[c.routes.long()]
            assert torch.equal(got, expected.view(65536, -1, band).transpose(0, 1)), (
                name
            )
            nerr = int((b(got) != c.out).sum())
            comparisons[name] = nerr
            ops[name] = a
            ops[name + "_total"] = lambda a=a, b=b: b(a())
    report = paired(ops, opt.repeats)
    print(
        "RESULT", c.rank, c.layer, [(k, round(v["ms"], 4)) for k, v in report.items()]
    )
    print("CHECK", comparisons, flush=True)
    return dict(**describe(c), timings=report, mismatches=comparisons)


def main():
    o = arguments().parse_args()
    rows = []
    for i in o.chunks.split(","):
        c = setup(prepare(load(o.rank, int(i))))
        rows.append(test(c, o))
        dump(rows)
        del c


if __name__ == "__main__":
    with torch.inference_mode():
        main()
