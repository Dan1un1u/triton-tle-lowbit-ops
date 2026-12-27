"""Partner-index sweep. Time the permutation separately from projected use."""

from functools import partial
import torch
import micro as m
from candidate import activation
from down_store import split
import gate_bit


def benchmark(c, a):
    plan = split(c.counts, 256)
    current = partial(
        activation, c, c.ec, c.es, c.counts, torch.bfloat16, "dual_square", plan, 2
    )
    q, s = current()
    res = {}
    fns = {"twin": current}
    permutes = {}
    for k in map(int, a.cuts.split(",")):
        prep = partial(gate_bit.pack, c.w13_weight, c.w13_weight_scale, k)
        permutes[str(k)] = prep
        w = prep()
        for h, v in zip(w, (c.w13_weight, c.w13_weight_scale)):
            restored = h.view(128, 384 // k, 2, k, -1).transpose(1, 2).reshape_as(v)
            assert torch.equal(restored, v)
        for t in map(int, a.casts.split(",")):
            for wr in map(int, a.warps.split(",")):
                name = f"p{k}_c{t}_w{wr}"
                fn = partial(gate_bit.apply, c, w, plan, k, t, wr)
                r = res[name] = {}
                x, y = fn(res=r)
                r["mismatch"] = [int((x != q).sum()), int((y != s).sum())]
                print("CHECK", k, name, r, flush=True)
                assert r["mismatch"] == [0, 0] and r["int8_mma"]
                fns[name] = fn
    if a.counters:
        assert len(fns) == 2
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        x, y = fns[name]()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert torch.equal(x, q) and torch.equal(y, s)
        return dict(layer=c.layer, resources=res)
    perf = m.paired(fns, a.repeats)
    cost = m.paired(permutes, a.repeats)
    print(
        "RESULT",
        c.rank,
        c.layer,
        sorted((round(v["ms"], 6), k) for k, v in perf.items()),
        flush=True,
    )
    return dict(
        layer=c.layer,
        chunk=c.chunk,
        rank=c.rank,
        scenario=c.scenario,
        resources=res,
        bench=perf,
        setup=cost,
    )


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--cuts", default="1,2,4,8,16,32,64,128")
    p.add_argument("--casts", default="0,1")
    p.add_argument("--warps", default="8")
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for scenario in a.scenarios.split(","):
            for k in a.chunks.split(","):
                rows.append(benchmark(m.prepare(m.load(a.rank, int(k), scenario)), a))
                m.dump(rows)
