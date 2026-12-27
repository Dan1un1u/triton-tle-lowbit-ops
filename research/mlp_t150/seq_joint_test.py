"""Cost and numerical effects of releasing a shared weight scale at the end of Down."""

from functools import partial
import torch
import seq_tiles_test as tt
import seq_joint as j
import seq_down_test as dt
import micro as m
import reference as ref


def verify(c):
    assert torch.equal(c.a[3], c.b[3])
    joint = c.z.view(2, 32768, 384).transpose(0, 1).reshape(32768, 768)
    q, s = ref.quant(joint.float())
    raw = q.view(32768, 2, 384).transpose(0, 1).contiguous().view(65536, 384)
    code, scale = j.quant(c, True)
    assert torch.equal(code, raw) and torch.equal(scale, s)
    x0, x1 = c.q.chunk(2)
    s0, s1 = c.t.chunk(2)
    next_scale = torch.where(s1 > 0, s1, s0)
    ratio = s0 / torch.where(next_scale > 0, next_scale, 1.0)
    c.ratio_max = float(ratio.max())
    c.ratio_min = float(ratio.min())
    seeded = torch.empty_like(c.y)
    exact = torch.empty_like(c.y)
    delay = torch.empty_like(c.y)
    orig = torch.empty_like(c.y)
    counts = c.sizes.tolist()
    lo = 0
    for e, size in enumerate(counts):
        if not size:
            continue
        r = slice(lo, lo + size)
        pos = c.ix[r].long()
        a, b = c.a[2][e], c.b[2][e]
        w = c.a[3][e].view(1, -1).float()
        exact[pos] = ref.project(q[r], torch.cat([a, b], 1), s[r], w)
        r0, r1 = ref.exact_dot(x0[r], a), ref.exact_dot(x1[r], b)
        u = r0.float() * s0[r, None]
        v = r1.float() * s1[r, None]
        if c.ratio_max <= 256:
            seeded[pos] = (
                ((r0.float() * ratio[r, None]).int() + r1).float()
                * next_scale[r, None]
                * w
            ).bfloat16()
        delay[pos] = ((u + v) * w).bfloat16()
        orig[pos] = ((u * w).bfloat16().float() + (v * w).bfloat16().float()).bfloat16()
        lo += size
    assert lo == 32768 and torch.equal(orig, c.y)
    return {
        0: orig,
        1: exact,
        2: delay,
        4: delay,
        **({3: seeded} if c.ratio_max <= 256 else {}),
    }


def screen(c, args):
    refdata = verify(c)
    refdata[5] = refdata[0]
    q0, q1 = (c.q, c.t), j.quant(c, True)
    output = dt.reference(c.y, c.w)
    metrics = tt.sample(c)
    metrics["ratio_range"] = [c.ratio_min, c.ratio_max]
    metrics["error"] = {}
    metrics["models"] = {}
    base = (128, 256, 64, 8, 2, -1)

    def pipeline(spec):
        return j.launch(c, j.quant(c, spec[-1] == 1), spec)

    jobs = {"separate": partial(pipeline, base)}
    for mode, result in refdata.items():
        y = dt.reference(result, c.w)
        metrics["models"][mode] = dict(
            pre=dt.discrepancy(result, c.y), merge=dt.discrepancy(y, output)
        )
    for st in args.specs.split(","):
        conf = tuple(map(int, st.split("x")))
        mode = conf[-1]
        if mode == 3 and c.ratio_max > 256:
            print("excluded", c.ratio_max)
            continue
        print("TEST", st, flush=True)
        t = j.launch(
            c, q1 if mode == 1 else q0, conf, metrics["resource"].setdefault(st, {})
        )
        ck = dt.discrepancy(t, refdata[mode])
        metrics["error"][st] = ck
        assert ck["l2"] < 0.01 and (mode not in (0, 5) or ck["changes"] == 0), ck
        jobs[st] = partial(pipeline, conf)
    metrics["bench"] = m.paired(jobs, args.repeats)
    print(
        c.layer,
        c.rank,
        c.chunk,
        [(k, round(r["merge"]["l2"], 6)) for k, r in metrics["models"].items()],
        {k: round(x["ms"], 4) for k, x in metrics["bench"].items()},
        flush=True,
    )
    return metrics


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    p = m.arguments()
    p.add_argument(
        "--specs",
        default="128x256x64x8x2x0,128x256x64x8x2x1,128x256x64x8x2x2,256x256x64x16x2x0,256x256x64x16x2x1,128x128x64x4x2x0",
    )
    a = p.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            rows.append(screen(tt.case(a.rank, ch), a))
            m.dump(rows)
