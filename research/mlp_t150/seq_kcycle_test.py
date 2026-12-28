"""Evaluate register pressure, pipeline depth, shape and loop control at fixed arithmetic."""

from functools import partial

import torch
import micro as m
import seq_tiles_test as fixtures
import seq_joint
import seq_kcycle


def test(c, a):
    assert torch.equal(c.a[3], c.b[3])
    base = partial(seq_joint.launch, c, (c.q, c.t), (128, 256, 64, 8, 2, 4))
    ctrl = base()
    rows = {}
    failed = {}
    jobs = {"orig": base}
    for name in a.specs.split(","):
        run = partial(seq_kcycle.run, c, tuple(map(int, name.split("x"))))
        info = {}
        try:
            value = run(info)
        except Exception as exc:
            if (
                "OutOfResources" not in type(exc).__name__
                and "out of resource" not in str(exc).lower()
            ):
                raise
            failed[name] = str(exc).splitlines()[0][:160]
            print("SKIP", name, failed[name], flush=True)
            continue
        n = int((ctrl.view(torch.int16) != value.view(torch.int16)).sum())
        print("DOT", name, n, info, flush=True)
        if n:
            failed[name] = dict(mismatches=n)
            continue
        rows[name] = info
        jobs[name] = run
    times = m.paired(jobs, a.repeats)
    print(
        "KCYCLE",
        c.rank,
        c.chunk,
        {k: round(v["ms"], 5) for k, v in times.items()},
        flush=True,
    )
    return dict(
        rank=c.rank,
        chunk=c.chunk,
        layer=c.layer,
        resource=rows,
        failed=failed,
        bench=times,
    )


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument(
        "--specs",
        default="128x256x64x8x2x0x0,128x256x64x8x3x0x0,128x256x64x8x4x0x0,128x256x128x8x2x0x0,128x256x32x8x3x0x0,128x256x64x8x2x1x0,128x256x64x8x2x2x0,128x256x64x8x2x3x0,128x256x64x8x2x0x1,128x128x64x4x2x0x0,128x256x64x16x2x0x0,64x256x64x4x2x0x1",
    )
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            for rank in (a.rank, 1 - a.rank):
                rows.append(test(fixtures.case(rank, ch), a))
                m.dump(rows)
