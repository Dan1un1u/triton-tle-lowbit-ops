"""One-variable projection tests. Timed outputs must match the locked projection bitwise."""

import torch
from micro import (
    load,
    prepare,
    setup,
    arguments,
    dump,
    graph,
    paired,
    tm,
    expert_row_tiles,
    describe,
)
from reference import compare


# bm,bn,bk,warps,stages,direct,short,scatter,column-first
G0 = (256, 256, 64, 8, 2, True, 128, False, False)
D0 = (128, 128, 64, 4, 1, False, 0, True, False)
GTESTS = {
    "frozen": G0,
    "gstage1": (256, 256, 64, 8, 1, True, 128, False, False),
    "gshort64": (256, 256, 64, 8, 2, True, 64, False, False),
    "g128x256": (128, 256, 64, 8, 2, True, 64, False, False),
    "g256x128": (256, 128, 64, 8, 2, True, 128, False, False),
    "gcol": (256, 256, 64, 8, 2, True, 128, False, True),
    "g128x256w4": (128, 256, 64, 4, 2, True, 64, False, False),
    "g128x256s1": (128, 256, 64, 4, 1, True, 64, False, False),
}
DTESTS = {
    "frozen": D0,
    "dnoscat": (128, 128, 64, 4, 1, False, 0, False, False),
    "ddirect": (128, 128, 64, 4, 1, True, 0, True, False),
    "dshort": (128, 128, 64, 4, 1, True, 64, True, False),
    "dwhole": (128, 128, 64, 4, 1, True, 128, True, False),
    "dwide": (128, 256, 64, 4, 1, True, 64, True, False),
    "dwide8": (128, 256, 64, 8, 1, True, 64, True, False),
    "dwide8s2": (128, 256, 64, 8, 2, True, 64, True, False),
    "d64x256": (64, 256, 64, 4, 1, True, 64, True, False),
    "d64x256s2": (64, 256, 64, 4, 2, True, 64, True, False),
    "d64x512": (64, 512, 64, 8, 1, True, 64, True, False),
    "d256x256": (256, 256, 64, 8, 2, True, 128, True, False),
    "d256x128": (256, 128, 64, 8, 2, True, 128, True, False),
}


def setup_projection(c, stage, config, res):
    g = stage == "gate"
    bm, bn, bk, w, stages, direct, short, scatter, col = config
    a, weight, s, ws = (
        (c.ec, c.w13_weight, c.es, c.w13_weight_scale)
        if g
        else (c.q, c.w2_weight, c.s, c.w2_weight_scale)
    )
    offsets = expert_row_tiles(c.counts, block_m=bm)

    def run():
        return tm.blocked_expert_gemm(
            a,
            weight,
            s,
            ws,
            offsets,
            output_dtype=torch.bfloat16,
            block_shape=(bm, bn, bk),
            num_stages=stages,
            num_warps=w,
            output_routes=c.routes if scatter else None,
            resources=res,
            column_major_tiles=col,
            read_full_tiles=True,
            direct_tile_lookup=direct,
            short_m=short,
        )

    return run


def test(c, stage, configs, args):
    measures = {}
    for name, config in configs.items():
        resources = {}
        fn = setup_projection(c, stage, config, resources)
        expected = (
            c.g if stage == "gate" else (c.y if config[7] else c.y[c.routes.long()])
        )
        try:
            check, out = graph(fn)
            check.replay()
            torch.cuda.synchronize()
        except Exception as e:
            if type(e).__name__ not in ("OutOfResources", "CompilationError"):
                raise
            print("WARN", name, repr(e)[:160])
            continue
        if not torch.equal(out, expected):
            print("WARN wrong", name, compare(out, expected))
            del check, out
            continue
        measures[name] = (fn, resources)
        del check, out
    latency = paired(
        {k: pair[0] for k, pair in measures.items()}, args.repeats, args.inner
    )
    report = {
        name: dict(**latency[name], **resources, config=configs[name], bitwise=True)
        for name, (fn, resources) in measures.items()
    }
    print(
        "RESULT",
        stage,
        c.rank,
        c.layer,
        [
            (k, round(v["ms"], 4), v["registers"], v["spills"])
            for k, v in report.items()
        ],
    )
    return report


def main():
    p = arguments()
    p.add_argument("--only")
    p.add_argument("--stage", default="gate,down")
    a = p.parse_args()
    rows = []
    for chunk in a.chunks.split(","):
        c = setup(prepare(load(a.rank, int(chunk))))
        row = describe(c)
        for stage, configs in [("gate", GTESTS), ("down", DTESTS)]:
            if stage not in a.stage.split(","):
                continue
            if a.only:
                configs = {
                    k: v
                    for k, v in configs.items()
                    if k == "frozen" or k in a.only.split(",")
                }
            row[stage] = test(c, stage, configs, a)
        rows.append(row)
        dump(rows)
        del c


if __name__ == "__main__":
    with torch.inference_mode():
        main()
