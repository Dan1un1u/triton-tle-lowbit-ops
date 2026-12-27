"""Same-tile occupancy and staging tests on the exact production epilogue.

Only previously untested combinations at the final Gate + Down widths.
Controlled graph timing includes Gate quantization, and Down up to BF16 store.
"""

import torch
from functools import partial
import micro as m
import down_store
import mlp_kernels as mk


def gate(c, config, plan, res):
    M, _, K, w, stages = config
    cap = 65536 // M + 127
    assert plan[-1].numel() == cap
    y = torch.empty((65536, 384), device="cuda", dtype=torch.bfloat16)
    q = torch.empty_like(y, dtype=torch.int8)
    s = torch.empty((65536,), device="cuda")
    k = mk._twin_gate[(cap * 3,)](
        c.ec,
        c.w13_weight,
        c.es,
        c.w13_weight_scale,
        *plan,
        y,
        s,
        M,
        M // 2,
        K,
        False,
        2,
        num_warps=w,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    mk._finish_packed[(65536 // 2,)](y, q, s, 2, num_warps=2, enable_fp_fusion=False)
    res.update(regs=k.n_regs, smem=k.metadata.shared, spills=k.n_spills)
    return q, s


def down(c, config, plan, res):
    return down_store.launch(
        c, c.q, c.s, c.routes, c.counts, *config, res=res, plan=plan
    )


SHAPES = {
    "gate": [
        (256, 256, 64, 8, 2),
        (256, 256, 64, 16, 2),
        (256, 256, 64, 16, 3),
        (256, 256, 64, 8, 3),
        (256, 256, 128, 8, 1),
        (256, 256, 128, 16, 1),
        (256, 256, 128, 8, 2),
        (256, 256, 128, 16, 2),
        (128, 256, 64, 4, 2),
        (128, 256, 64, 8, 3),
        (128, 256, 128, 8, 2),
        (128, 256, 64, 8, 4),
        (512, 256, 64, 16, 2),
        (512, 256, 64, 16, 1),
    ],
    "down": [
        (128, 512, 64, 16, 1),
        (128, 512, 64, 16, 2),
        (128, 512, 128, 16, 1),
        (64, 512, 64, 8, 1),
        (64, 512, 64, 8, 2),
        (64, 512, 64, 16, 1),
        (64, 512, 128, 8, 1),
        (256, 256, 64, 16, 1),
        (256, 256, 64, 16, 2),
        (256, 256, 128, 16, 1),
        (256, 256, 128, 16, 2),
        (256, 128, 64, 8, 2),
        (256, 128, 128, 8, 1),
    ],
}


def bench(c, side, args):
    shapes = SHAPES[side]
    if args.only:
        shapes = [shapes[int(i)] for i in args.only.split(",")]
    outs = {}
    resources = {}
    timings = {}
    plans = {q[0]: down_store.split(c.counts, q[0]) for q in shapes}
    goal = [c.y] if side == "down" else gate(c, shapes[0], plans[shapes[0][0]], {})
    for config in shapes:
        key = "_".join(str(q) for q in config)
        res = resources[key] = {}
        f = partial(gate if side == "gate" else down, c, config, plans[config[0]], res)
        try:
            data = f()
        except Exception as exc:
            if type(exc).__name__ not in (
                "OutOfResources",
                "CompilationError",
                "CompileTimeAssertionFailure",
            ):
                raise
            res.update(error=type(exc).__name__, reason=str(exc)[-275:])
            continue
        if side == "down":
            data = [data]
        assert all(torch.equal(t, r) for t, r in zip(goal, data)), (side, key)
        print("CHECK", c.layer, side, key, res, flush=True)
        outs[key] = f
    if args.counters:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for f in outs.values():
            f()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        timings = m.paired(outs, args.repeats)
        best = sorted((round(v["ms"], 4), k) for k, v in timings.items())
        print(
            "RESULT",
            side,
            c.layer,
            next(iter(timings.values()))["ms"],
            best[:4],
            flush=True,
        )
    return dict(
        side=side,
        layer=c.layer,
        rank=c.rank,
        chunk=c.chunk,
        resources=resources,
        timings=timings,
    )


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--side", choices=["down", "gate"], required=True)
    p.add_argument("--only")
    p.add_argument("--counters", action="store_true")
    args = p.parse_args()
    rows = []
    for ch in args.chunks.split(","):
        c = m.setup(m.prepare(m.load(args.rank, int(ch))))
        rows.append(bench(c, args.side, args))
        m.dump(rows)
        del c
