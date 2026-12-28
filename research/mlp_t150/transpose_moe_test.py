"""Real GPU fixtures, rotate launch order, reject any transpose rounding differences."""

from functools import partial
import torch
import micro
import seq_tiles_test
import seq_joint
import seq_shard
import transpose_moe


def gate(c):
    y = torch.empty_like(c.z)
    seq_shard._two_halves[(c.gp[-1].numel() * 6,)](
        c.x,
        c.a[0],
        c.b[0],
        c.s,
        c.a[1],
        c.b[1],
        *c.gp,
        y,
        256,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return y


def test(c, args):
    fns = {
        "gate": partial(gate, c),
        "down": partial(seq_joint.launch, c, (c.q, c.t), (128, 256, 64, 8, 2, 4)),
    }
    targets = [fns["down"](), fns["gate"]()]
    resources = {}
    invalid = {}
    for key in args.specs.split(","):
        cfg = tuple(map(int, key.split("x")))
        op = partial(transpose_moe.run, c, cfg)
        info = {}
        try:
            out = op(info=info)
        except Exception as exc:
            if (
                "OutOfResources" not in type(exc).__name__
                and "out of resource" not in str(exc).lower()
            ):
                raise
            invalid[key] = str(exc).splitlines()[0][:160]
            continue
        n = int((out.view(torch.int16) != targets[cfg[0]].view(torch.int16)).sum())
        print("CHECK", key, n, info, flush=True)
        if n:
            invalid[key] = dict(mismatches=n)
            continue
        fns[key] = op
        resources[key] = info
    times = micro.paired(fns, args.repeats)
    print(
        "SWAP",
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
        resources=resources,
        invalid=invalid,
        bitwise=list(resources),
    )


if __name__ == "__main__":
    p = micro.arguments()
    p.add_argument(
        "--specs", default=",".join(f"{j}x{i}x256x8" for j in (0, 1) for i in (2, 3, 1))
    )
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            for rank in (a.rank, 1 - a.rank):
                for scenario in a.scenarios.split(","):
                    r = test(seq_tiles_test.case(rank, ch, scenario), a)
                    rows.append(dict(scenario=scenario, **r))
                    micro.dump(rows)
