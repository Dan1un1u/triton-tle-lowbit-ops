"""Isolate K unroll, issue order and tile visitation from quantization and staging."""

from functools import partial
import torch
from triton.runtime.errors import OutOfResources
import micro as m
from candidate import activation
from down_store import split
import gate_issue as gi


def configurations(group):
    if group == "order":
        return [(1, k, v, 0, 8, 2) for k in range(4) for v in range(4)]
    if group == "unroll":
        return [
            (u, k, 2, 0, 8, n)
            for u, n in ((2, 1), (2, 2), (4, 1), (1, 3))
            for k in (0, 1, 2)
        ]
    if group == "window":
        return [(1, 0, 2, n, 8, 2) for n in [0, 2, 4, 8, 16, 32, 64, 128, 383]]
    return [tuple(map(int, x.split("x"))) for x in group.split(",")]


def bench(c, a):
    pl = split(c.counts, 256)
    orig = partial(
        activation, c, c.ec, c.es, c.counts, torch.bfloat16, "dual_square", pl, 2
    )
    ref = orig()
    methods = {"current": orig}
    data = dict(rank=c.rank, layer=c.layer, scenario=c.scenario, cfg={})
    for cfg in configurations(a.group):
        key = "x".join(map(str, cfg))
        fn = partial(gi.apply, c, pl, cfg)
        r = data["cfg"][key] = {}
        try:
            q, s = fn(res=r)
        except OutOfResources as ex:
            r["failed"] = str(ex)[:190]
            print("SKIP", cfg, r, flush=True)
            continue
        assert torch.equal(q, ref[0]) and torch.equal(s, ref[1])
        r["exact"] = True
        methods[key] = fn
        print("CHECK", cfg, r, flush=True)
    if a.counters:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for fn in methods.values():
            fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return None
    data["bench"] = m.paired(methods, a.repeats, a.inner)
    ordered = sorted(
        ((k, v["ms"]) for k, v in data["bench"].items()), key=lambda kv: kv[1]
    )
    print("RESULT", c.layer, data["bench"]["current"]["ms"], ordered[:3], flush=True)
    return data


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--group", default="order")
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for scenario in a.scenarios.split(","):
            for k in a.chunks.split(","):
                c = m.prepare(m.load(a.rank, int(k), scenario))
                c.scenario = scenario
                rows.append(bench(c, a))
                if not a.counters:
                    m.dump(rows)
