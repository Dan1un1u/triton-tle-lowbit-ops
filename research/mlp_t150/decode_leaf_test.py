"""Reordered TopK validation and exact three-column Decode SiLU."""

from functools import partial
import torch
import decode_leaf as leaf
import top8
import micro as m
import rounding
import decode_test as dt
from router_bench import run as vendor


def cmp(rows, ref, val):
    return dict(
        count=rows,
        diff=[
            int((x.view(torch.uint8) != y.contiguous().view(torch.uint8)).sum())
            for x, y in zip(ref, val)
        ],
    )


def rank_checks(rank, n):
    raw = torch.load(
        f"/fixtures/decode-r{rank}.pt", weights_only=True, map_location="cpu"
    )
    usable = [t for t in raw if "router_weight" in t]
    assert len(usable) == 4 and len(raw) == 48
    inputs = [(t["x"].cuda(), t["router_weight"].cuda()) for t in usable]
    opts = {"window": top8.combined}
    for k in (1, 2, 3):
        opts["m" + str(k)] = lambda x, w, k=k: leaf.rank(x, k, w)
    report = {}
    seen = {}
    for key, f in opts.items():
        r = [f(x, w) for x, w in inputs]
        ref = [
            torch.cat([t[q] for t in usable]).cuda()
            for q in ("logits", "weights", "ids")
        ]
        v = [torch.cat(a) for a in zip(*r)]
        seen[key] = cmp(len(v[0]), ref, v)
    cases = {"tied": torch.randint(-8, 8, (4096, 128), device="cuda").bfloat16()}
    for scale in (0.0, 1e-4, 1.0, 8.0, 48.0, 256.0):
        cases[str(scale)] = (torch.randn(4096, 128, device="cuda") * scale).bfloat16()
    for c in range(4):
        x = m.load(rank, c)
        cases["p" + str(c)] = torch.nn.functional.linear(
            x.x, raw[x.layer]["router_weight"].cuda()
        )
        del x
    cases["decode48"] = torch.cat([t["logits"] for t in raw]).cuda()
    checks = {}
    for name, d in cases.items():
        oracle = vendor(d, "torch")
        checks[name] = {}
        for k in (1, 2, 3):
            _, a, b, info = leaf.rank(d, k, report=True)
            checks[name][k] = {**cmp(len(d), oracle, (a, b)), **info}
    timings = m.paired(
        {
            key: (lambda f=f: [f(x, w) for x, w in inputs * 12])
            for key, f in opts.items()
        },
        n,
    )
    report = dict(
        decode=seen,
        distinct_projection_weights=len(usable),
        checks=checks,
        times=timings,
        us={k: 1000 * v["ms"] / 48 for k, v in timings.items()},
    )
    report["exact"] = {
        k: not any(seen["m" + str(k)]["diff"])
        and all(not any(c[k]["diff"]) for c in checks.values())
        for k in (1, 2, 3)
    }
    print("rank", rank, report["exact"], report["us"], flush=True)
    return report


def act_checks(rank, n):
    data = dt.data(rank, False)
    x = [dt.original(d.g) for d in data]
    inp = torch.cat(x)
    stress = torch.cat(
        [inp, torch.zeros_like(inp)]
        + [
            (torch.randn((2048, 768), device="cuda") * v).bfloat16()
            for v in (1e-13, 0.1, 1.0, 32.0, 1e6)
        ]
    )
    cases = {"current": partial(rounding.apply, mode=1)}
    checks = {}
    ref = cases["current"](stress)
    for part in (64, 128):
        for w in (1, 2, 4):
            name = str(part) + "x" + str(w)
            cases[name] = partial(leaf.act, part=part, warps=w)
            u, v, o = cases[name](stress, report=True)
            checks[name] = {**cmp(len(stress), ref, (u, v)), **o}
    # 48 kernel launches per graph in each comparison. Record repeated rows separately.
    events = m.paired(
        {key: lambda f=f: [f(z) for z in x * 12] for key, f in cases.items()}, n
    )
    report = dict(
        real_layers=[d.layer for d in data],
        checks=checks,
        times=events,
        us={k: 1000 * t["ms"] / 48 for k, t in events.items()},
    )
    print("activation", rank, report["us"], flush=True)
    assert all(not any(t["diff"]) for t in checks.values())
    return report


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--limit", choices=("all", "route", "act"), default="all")
    a = p.parse_args()
    trials = []
    torch.manual_seed(493)
    with torch.inference_mode():
        for i in [a.rank, 1 - a.rank]:
            results = {"partition": i}
            trials.append(results)
            if a.limit != "act":
                results["router"] = rank_checks(i, a.repeats)
                m.dump(trials)
            if a.limit != "route":
                results["act"] = act_checks(i, a.repeats)
                m.dump(trials)
