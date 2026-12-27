import argparse
import torch
from functools import partial
import micro as m
import decode_test as dt
import decode_kernels as dk
import packed_dot as pk


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--keys", default="dg")
    p.add_argument("--repeats", type=int, default=19)
    a = p.parse_args()
    cases = dt.data(a.rank, False)
    results = {}
    for k in a.keys:
        inputs = [getattr(d, k) for d in cases]

        def baseline():
            return [
                (dt.original(t) if k == "g" else dk.apply(*t, dk.DOWN)) for t in inputs
            ]

        def packed(cfg, resources):
            return [pk.apply(*t, *cfg, res=resources) for t in inputs]

        rows = baseline()
        cfgs = []
        if k == "g":
            pairs = [(1, 64), (2, 32), (4, 16), (1, 128), (2, 64), (4, 32), (8, 16)]
        else:
            pairs = [
                (4, 16),
                (8, 8),
                (8, 16),
                (4, 8),
                (2, 32),
                (2, 16),
                (1, 32),
                (16, 8),
            ]
        for b, lanes in pairs:
            for v in (1, 2, 4):
                if (512 if k == "g" else 96) % (lanes * v):
                    continue
                for order in [False, True]:
                    for flip in (False, True):
                        cfgs.append((b, lanes, v, order, flip, True, 1))
        res = {}
        raw = {}
        for i in range(0, len(cfgs), 18):
            fns = {"control" + str(i): baseline}
            for cfg in cfgs[i : i + 18]:
                name = str(cfg)
                fn = fns[name] = partial(packed, cfg, res.setdefault(name, {}))
                assert all(torch.equal(x, y) for x, y in zip(fn(), rows))
            out = m.paired(fns, a.repeats, inner=7)
            raw.update(out)
            print(
                "RESULT",
                k,
                i,
                "base",
                out["control" + str(i)]["ms"] * 250,
                sorted((round(v["ms"] * 250, 3), name) for name, v in out.items())[:3],
            )
        results[k] = dict(times=raw, resources=res)
        m.dump(results)


if __name__ == "__main__":
    main()
