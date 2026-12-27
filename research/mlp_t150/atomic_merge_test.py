"""Compare atomic partial sums with ordered reference, including clears and casts."""

from functools import partial
import torch

import atomic_merge
from candidate import activation
from down_store import split, launch
import micro as m
from acceptance_test import error


def test(c, a):
    plan = split(c.counts, 256)
    q, s = activation(c, c.ec, c.es, c.counts, torch.bfloat16, "dual_square", plan, 2)
    proj = partial(launch, c, q, s, c.routes, c.counts, 256, 256, 64, 16, 2, plan=plan)

    def current():
        return m.reduce(c, proj())

    y = proj()
    base = current()
    # Independent deterministic FP32 product+ordered addition, and a higher precision
    # bound on the unrounded result. Atomics can use a different local sum tree.
    weights = c.weights.float().reshape(8192, 8, 1)
    vy = y.view(8192, 8, 2048)
    ref = torch.zeros_like(base, dtype=torch.float32)
    for jj in range(8):
        ref = ref + vy[:, jj, :].float() * weights[:, jj, :]
    stable = ref.bfloat16()
    stats = {}
    ops = {"base": current, "down": proj}
    selected = a.specs.split(",")
    for tag in selected:
        groups, post, n, order, w, stages = map(int, tag.split("x"))
        r = stats[tag] = {}
        fn = partial(
            atomic_merge.apply,
            c,
            q,
            s,
            plan,
            groups,
            bool(post),
            n,
            bool(order),
            w,
            stages,
        )
        yy = fn(res=r)
        if groups == 8:
            assert torch.equal(yy, y)
            ops[tag] = fn
            continue

        def combined(fn=fn, groups=groups):
            z = fn()
            if groups == 1:
                return z[0].bfloat16()
            return z.sum(0).bfloat16()

        t = combined()
        r["reference"] = error(t, stable)
        r["drift"] = error(t, base)
        r["unstable"] = [int((combined() != t).sum()) for _ in range(3)]
        ops[tag] = combined
        print("CHECK", tag, r, flush=True)
    if a.counters:
        assert len(selected) == 1
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        ops[selected[0]]()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        t = {}
    else:
        t = m.paired(ops, a.repeats)
    print(
        "RESULT",
        c.rank,
        c.layer,
        [(k, round(v["ms"], 5)) for k, v in t.items()],
        flush=True,
    )
    return dict(
        rank=c.rank,
        layer=c.layer,
        chunk=c.chunk,
        scenario=c.scenario,
        stats=stats,
        bench=t,
    )


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument(
        "--specs",
        default="8x0x256x0x16x2,1x1x256x0x16x2,1x0x256x0x16x2,1x1x256x1x16x2,1x1x128x0x8x2,1x1x128x1x8x2,2x1x256x0x16x2",
    )
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for s in a.scenarios.split(","):
            for k in a.chunks.split(","):
                rows.append(test(m.prepare(m.load(a.rank, int(k), s)), a))
                m.dump(rows)
