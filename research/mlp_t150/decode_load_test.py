"""Timing controls include the same four distinct layers in every graph."""

from functools import partial
import torch
import micro
import decode_kernels as dk
import decode_load as dl
import decode_test as dt
import reference


def projection(xs):
    return dt.apply(xs, None if xs[1].size(2) == 2048 else dk.DOWN)


def check(xs):
    x, w, s, v, ids = xs
    sums = dl.shape(xs, False)
    assert torch.equal(sums.sum(1), dl.control(xs, 1024).view(-1, 8).sum(0))
    for b in (512, 1024, 2048):
        assert torch.equal(
            sums.sum(1), dl.control(xs, b, True, True).view(8, -1).sum(1)
        )
    iv = ids.long().flatten()
    actual = dl.shape(xs, True)
    dot = torch.cat(
        [
            reference.exact_dot(x[row : row + 1], w[index])
            for j, index in enumerate(iv.cpu().tolist())
            for row in [0 if len(x) == 1 else j]
        ]
    )
    assert torch.equal(actual, dot)
    value = (
        dot.float() * s.reshape(-1, 1) * v.index_select(0, iv).view(8, -1)
    ).bfloat16()
    assert torch.equal(value.view(torch.int16), projection(xs).view(torch.int16))


def run(data, name, n):
    xs = [getattr(c, name) for c in data]
    for x in xs:
        check(x)
    fns = {
        "full": projection,
        "shape": partial(dl.shape, dot=False),
        "dot": partial(dl.shape, dot=True),
        "direct": partial(dl.control, indirect=False, front=True),
        "uniform": partial(dl.control, front=True),
        "indirect": dl.control,
        "small": partial(dl.control, b=512),
        "big": partial(dl.control, b=2048),
        "block4": partial(dl.control, b=2048, warps=4),
    }
    ops = {k: (lambda fn=fn: [fn(x) for x in xs]) for k, fn in fns.items()}
    times = micro.paired(ops, n)
    size = xs[0][1][0].numel() * 8
    row = {
        k: dict(us=t["ms"] * 1000 / len(xs), gb_s=size * len(xs) / (t["ms"] * 1e6), **t)
        for k, t in times.items()
    }
    print("LOAD", name, {k: round(v["us"], 3) for k, v in row.items()}, flush=True)
    return dict(
        projection=name,
        ok=True,
        rank=data[0].rank,
        layers=[d.layer for d in data],
        logical_weight_bytes=size,
        bench=row,
    )


if __name__ == "__main__":
    args = micro.arguments().parse_args()
    rows = []
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        for rank in (args.rank, 1 - args.rank):
            data = dt.data(rank, False)
            for name in ("g", "d"):
                rows.append(run(data, name, args.repeats))
                micro.dump(rows)
