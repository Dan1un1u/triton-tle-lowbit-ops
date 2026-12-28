"""M79. Graph timing and exact local checks, before touching the peer exchange."""

import torch
import micro as m
import decode_test as dt
import decode_packet
import decode_reduce as r
import decode_accumulate as acc
import decode_kernels as dk
import reference as ref


def base(t):
    return decode_packet.local(dt.apply(t.d, dk.DOWN), t.weights)


def control(t):
    return r.apply(*t.d, t.weights, 1, 16, 1)


def oracle(t):
    x, w, s, sw, ids = t.d
    codes = ids.long().flatten()
    dot = torch.cat(
        [ref.exact_dot(x[j : j + 1], w[i]) for j, i in enumerate(codes.cpu().tolist())]
    )
    v = (
        dot.float() * s.reshape(8, 1) * sw.index_select(0, codes).reshape(8, -1)
    ).bfloat16()
    assert torch.equal(v, t.down)
    y = torch.zeros(2048, dtype=torch.float32)
    for j, (row, weight) in enumerate(zip(v.cpu(), t.weights.flatten().cpu())):
        y = (y.double() + row.double() * weight.double()).float()
    return y.view(1, -1).bfloat16().cuda()


def run(a, rank):
    cases = dt.data(rank, False)
    expected = [oracle(t) for t in cases]
    options = [tuple(map(int, key.split("_"))) for key in a.specs.split(",")]
    methods = {"two": base, "tensor": control}
    resources = {}
    for cfg in options:
        name = "_".join(map(str, cfg))
        acc.run(cases[0].d, cases[0].weights, cfg, resources.setdefault(name, {}))
        methods[name] = lambda c, cfg=cfg: acc.run(c.d, c.weights, cfg)
    ops = {}
    errors = {}
    for name, fn in methods.items():
        ops[name] = lambda fn=fn: [fn(t) for t in cases]
        vs = ops[name]()
        errors[name] = dict(
            diff=sum(
                int((x.view(torch.int16) != y.view(torch.int16)).sum())
                for x, y in zip(vs, expected)
            ),
            relative=max(ref.compare(x, y) for x, y in zip(vs, expected)),
        )
        assert errors[name]["relative"] < 0.01
    t = m.paired(ops, a.repeats, inner=4)
    bench = {k: dict(us=v["ms"] * 1000 / len(cases), **v) for k, v in t.items()}
    print("TIME", rank, {k: round(v["us"], 4) for k, v in bench.items()}, flush=True)
    return dict(rank=rank, bench=bench, errors=errors, resources=resources)


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument(
        "--specs",
        default=",".join(
            f"{b}_{k}_{w}_{u}"
            for b, k, w in (
                (2, 32, 1),
                (4, 16, 1),
                (4, 32, 1),
                (8, 16, 1),
                (8, 32, 1),
                (8, 32, 2),
                (16, 32, 2),
            )
            for u in (2, 8)
        ),
    )
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for rank in (a.rank, 1 - a.rank):
        rows.append(run(a, rank))
        m.dump(rows)
