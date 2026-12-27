"""One-variable gate+activation boundary on four distinct real expert groups."""

import torch
import micro as m
import decode_test as dt
import decode_verify as dv
import decode_pairs as dp
import decode_kernels as dk
import reference as ref
import rounding


def run(case, kind, cfg, res=None):
    if kind == "current":
        return rounding.apply(dt.original(case.g), 1, 4)
    if kind == "warp":
        return rounding.apply(dt.original(case.g), 1, cfg)
    if kind == "vector":
        return dp.quant(dt.original(case.g), mode=cfg, six=True, res=res)
    if kind == "pair":
        return dp.quant(dp.fused(case.g, cfg, res), warps=4, res=res)
    if kind == "six":
        return dp.quant(dp.fused(case.g, cfg, res), six=True, res=res)
    raise ValueError(kind)


def batch(cases, kind, cfg, down=False):
    y = []
    for case in cases:
        q, s = run(case, kind, cfg)
        if down:
            y.append(dk.apply(*dt.route(case, False, (q, s)), dk.DOWN))
        else:
            y.append((q, s))
    return y


def target(c):
    g = dv.independent(c.g)
    assert torch.equal(g, c.gate)
    return ref.quant(ref.activate(g))


def check(cases, targets, method, cfg, scope, record):
    rb = {}
    for c, gold in zip(cases, targets):
        z = run(c, method, cfg, rb)
        if not all(torch.equal(a, b) for a, b in zip(gold, z)):
            record.setdefault("fail", []).append(
                [
                    scope,
                    c.layer,
                    method,
                    str(cfg),
                    [int((a != b).sum()) for a, b in zip(gold, z)],
                ]
            )
            return False
    record["resources"][method + str(cfg)] = rb
    return True


def main():
    p = m.arguments()
    p.add_argument("--mode", type=int, default=1, choices=(1, 2))
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    tests = [("current", 0)] + [("warp", i) for i in (1, 2, 8)] + [("vector", a.mode)]
    shapes = [
        (1, 512, 1),
        (1, 256, 1),
        (1, 128, 1),
        (2, 128, 1),
        (2, 64, 1),
        (2, 256, 1),
        (2, 128, 2),
        (1, 64, 1),
        (1, 256, 2),
        (4, 64, 1),
        (4, 32, 1),
        (2, 32, 1),
        (1, 32, 1),
        (4, 128, 2),
        (2, 512, 2),
    ]
    tests += [("pair", (n, k, w, 1, a.mode)) for n, k, w in shapes]
    if a.counters:
        cases = dt.data(a.rank, False)[-1:]
        configs = [("current", 0), ("vector", 1), ("pair", (1, 256, 1, 1, 1))]
        for name, cfg in configs:
            batch(cases, name, cfg)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for name, cfg in configs:
            batch(cases, name, cfg)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    record = dict(rank=a.rank, resources={}, ms={}, us={})
    valid = tests
    for sc in a.scenarios.split(","):
        cases = dt.data(a.rank, False, scenario=sc)
        targets = [target(c) for c in cases]
        valid = [
            (kind, cfg)
            for kind, cfg in valid
            if check(cases, targets, kind, cfg, sc, record)
        ]
        assert ("current", 0) in valid
    cases = dt.data(a.rank, False)
    targets = [target(c) for c in cases]
    choices = {kind + str(cfg): (kind, cfg) for kind, cfg in valid}

    def timing(k, items, down=False):
        funcs = {
            key: lambda key=key: batch(cases, *choices[key], down) for key in items
        }
        times = m.paired(funcs, a.repeats, inner=a.inner)
        record["ms"][k] = times
        record["us"][k] = {
            name: r["ms"] * 1000 / len(cases) for name, r in times.items()
        }
        fast = sorted(record["us"][k].items(), key=lambda t: t[1])
        print(
            "RESULT",
            k,
            "base",
            record["us"][k]["current0"],
            "fast",
            fast[:4],
            flush=True,
        )
        m.dump(record)
        return [n for n, v in fast]

    order = timing("gate", list(choices))
    fast = next(choices[k][1] for k in order if choices[k][0] == "pair")
    for n in (1, 4, 16):
        cfg = (*fast[:3], n, fast[-1])
        for kind in ("pair", "six"):
            if check(cases, targets, kind, cfg, "real", record):
                choices[kind + str(cfg)] = (kind, cfg)
    shortlist = list(
        dict.fromkeys(
            ["current0"]
            + order[:4]
            + ["vector" + str(a.mode)]
            + [k for k in choices if k.startswith("six") or k not in order]
        )
    )
    shortlist = [k for k in shortlist if k in choices]
    timing("through_down", shortlist, True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
