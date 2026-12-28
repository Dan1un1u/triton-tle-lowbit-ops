"""Screen a K-loop checkpoint at fixed 384+384 arithmetic on both T150 partitions."""

from functools import partial
import torch
import micro
import seq_tiles_test
import seq_joint
import seq_checkpoint as cp


def standard(c):
    return seq_joint.launch(c, seq_joint.quant(c, False), (128, 256, 64, 8, 2, 4))


def test(c, args):
    assert torch.equal(c.a[3], c.b[3])
    ctrl = standard(c)
    pack = torch.cat((c.a[2], c.b[2]), dim=-1).contiguous()
    assert pack.numel() == 128 * 2048 * 768
    q, s = cp.quant(c)
    assert torch.equal(s, c.t)
    assert torch.equal(q, torch.cat(c.q.chunk(2), dim=1))
    table = {}
    invalid = {}
    fns = {"ref": partial(standard, c)}
    if args.parts:
        fns.update(
            ref_down=partial(seq_joint.launch, c, (c.q, c.t), (128, 256, 64, 8, 2, 4)),
            ref_q=partial(seq_joint.quant, c, False),
            packed_q=partial(cp.quant, c),
        )
    for key in args.specs.split(","):
        cfg = tuple(map(int, key.split("x")))
        f = partial(cp.run, c, pack, cfg)
        info = {}
        try:
            val = f(info=info)
        except Exception as exc:
            if (
                "OutOfResources" not in type(exc).__name__
                and "out of resource" not in str(exc).lower()
            ):
                raise
            invalid[key] = str(exc).splitlines()[0][:160]
            continue
        n = int((ctrl.view(torch.int16) != val.view(torch.int16)).sum())
        print("CHECKPOINT", key, n, info, flush=True)
        if n:
            invalid[key] = dict(mismatches=n)
            continue
        table[key] = info
        fns[key] = f
        if args.parts:
            fns[key + "_down"] = partial(f, (q, s))
    times = micro.paired(fns, args.repeats)
    print(
        "KMARK",
        c.rank,
        c.chunk,
        {k: round(t["ms"], 4) for k, t in times.items()},
        flush=True,
    )
    return dict(
        rank=c.rank,
        chunk=c.chunk,
        layer=c.layer,
        bench=times,
        resources=table,
        invalid=invalid,
        extra_bytes=pack.numel(),
        bitwise=list(table),
    )


if __name__ == "__main__":
    p = micro.arguments()
    p.add_argument(
        "--specs", default="0x256x8x2x1,1x256x8x2x1,2x256x8x2x1,3x256x8x2x1,4x256x8x2x1"
    )
    p.add_argument("--parts", action="store_true")
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            for rank in (a.rank, 1 - a.rank):
                for scenario in a.scenarios.split(","):
                    result = test(seq_tiles_test.case(rank, ch, scenario), a)
                    rows.append(dict(scenario=scenario, **result))
                    micro.dump(rows)
