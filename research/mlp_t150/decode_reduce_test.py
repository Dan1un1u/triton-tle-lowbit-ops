from pathlib import Path
import json
from decode_test import original, apply, merge, data
from decode_kernels import DOWN
from decode_reduce import apply as reduce_now
import micro as m
import reference as ref


def main():
    a = m.arguments().parse_args()
    cases = data(a.rank, False)
    ops = {
        "frozen": lambda: [merge(c, original(c.d)) for c in cases],
        "contracted": lambda: [merge(c, apply(c.d, DOWN)) for c in cases],
    }
    checks = {}
    for cfg in [
        (1, 8, 1),
        (1, 16, 1),
        (1, 16, 2),
        (2, 8, 1),
        (2, 8, 2),
        (2, 16, 1),
        (2, 16, 2),
        (2, 16, 4),
        (4, 8, 2),
        (4, 16, 2),
        (4, 16, 4),
        (4, 16, 8),
        (8, 8, 4),
        (8, 16, 4),
        (8, 16, 8),
        (2, 32, 4),
        (4, 32, 8),
    ]:
        k = str(cfg)
        fn = ops[k] = lambda cfg=cfg: [reduce_now(*c.d, c.weights, *cfg) for c in cases]
        checks[k] = max(ref.compare(v, c.y) for v, c in zip(fn(), cases))
        assert checks[k] < 0.01, (cfg, checks[k])
    times = m.paired(ops, a.repeats, inner=6)
    us = {k: round(v["ms"] * 1000 / len(cases), 4) for k, v in times.items()}
    print("RESULT", us, "max", max(checks.values()))
    Path("/reports/rows.json").write_text(
        json.dumps(dict(rank=a.rank, l2=checks, us=us, raw=times))
    )


if __name__ == "__main__":
    main()
