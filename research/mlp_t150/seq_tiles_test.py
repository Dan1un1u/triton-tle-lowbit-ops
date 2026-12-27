"""Screen tail-aware dispatch, retaining both raw partitions as a bitwise reference."""

from types import SimpleNamespace
from functools import partial
import torch
import micro as m
import seq_path
import seq_shard
import seq_tiles
import seq_counters
import order


def case(rank, ch, scenario="real"):
    u, v = m.load(0, ch, scenario), m.load(1, ch, scenario)
    for key in ("codes", "scales", "ids", "weights"):
        assert torch.equal(getattr(u, key), getattr(v, key))
    a, b = seq_counters.parameters(u), seq_counters.parameters(v)
    ids = u.ids.view(2, 4096, 8)[rank]
    inv, route, sizes, (gp, dp) = order.sort(ids, 256, 1, True, 1, True, False)
    x, s, z, q, t, y, ix = seq_path.selected(u.codes, u.scales, u.ids, rank, a, b, True)
    assert torch.equal(ix, route)
    return SimpleNamespace(
        rank=rank,
        chunk=ch,
        layer=u.layer,
        ids=ids,
        inv=inv,
        codes=u.codes.chunk(2)[rank],
        scales=u.scales.chunk(2)[rank],
        w=u.weights.view(2, 32768)[rank],
        x=x,
        s=s,
        a=a,
        b=b,
        z=z,
        q=q,
        t=t,
        y=y,
        ix=ix,
        gp=gp,
        dp=dp,
        sizes=sizes,
    )


def sample(c):
    def aligned(m):
        return int(((c.sizes + m - 1) // m).sum()) * m

    delta = (c.a[3].float() - c.b[3].float()).abs()
    return dict(
        rank=c.rank,
        chunk=c.chunk,
        layer=c.layer,
        counts=c.sizes.tolist(),
        padded={m: aligned(m) for m in (32, 64, 128, 256)},
        max_scale_delta=float(delta.max()),
        unequal_scales=int(torch.count_nonzero(delta)),
        resource={},
        bench={},
    )


def gate(c, spec, res=None):
    y = torch.empty_like(c.z)
    m0, p, w, st, o = spec
    plan = c.gp if m0 == 256 else c.dp
    args = (c.x, c.a[0], c.b[0], c.s, c.a[1], c.b[1], *plan, y, m0)
    grid = (plan[-1].numel() * 6,)

    def push(fn, args, n):
        k = fn[grid](*args, num_warps=n, num_stages=st, enable_fp_fusion=False)
        if res is not None:
            res.append((k.n_regs, k.n_spills, k.metadata.shared))

    if p == -1:
        push(seq_shard._two_halves, args, w)
    elif p >= 4:
        push(seq_tiles._scheduled, (*args, 3, o), w)
        push(seq_tiles._scheduled, (*args, p, o), w // 2)
    else:
        push(seq_tiles._scheduled, (*args, p, o), w)
    return y


def check(c, a):
    r = sample(c)
    ops = {"original": partial(gate, c, (256, -1, 8, 2, 0))}
    for tag in a.specs.split(","):
        spec = tuple(map(int, tag.split("x")))
        assert len(spec) == 5 and spec[0] in (128, 256)
        ops[tag] = partial(gate, c, spec)
    for key, f in ops.items():
        z = f(r["resource"].setdefault(key, []))
        assert torch.equal(z.view(torch.int16), c.z.view(torch.int16)), key
    r["bench"] = m.paired(ops, a.repeats)
    print(
        c.layer,
        c.rank,
        c.chunk,
        r["unequal_scales"],
        {k: round(x["ms"], 4) for k, x in r["bench"].items()},
        flush=True,
    )
    return r


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument(
        "--specs",
        default="256x2x8x2x0,256x1x8x2x1,256x1x8x2x2,256x4x8x2x0,256x5x8x2x0,128x1x4x2x0,128x1x8x2x0,128x0x4x2x0",
    )
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            rows.append(check(case(a.rank, ch), a))
            m.dump(rows)
