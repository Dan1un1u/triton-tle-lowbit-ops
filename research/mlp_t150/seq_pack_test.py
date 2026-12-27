"""AB/BA comparisons of K64 panels, including fanout and SwiGLU quantization."""

from functools import partial
import torch
import micro as m
import seq_pack as p
import seq_tiles_test as tt


def test(c, args):
    r = tt.sample(c)
    formats = set()
    specs = {}
    for tag in ["000"] + args.specs.split(","):
        assert len(tag) == 3
        a, b, d = map(int, tag)
        if args.remote_only and tag != "000":
            b, d = (0, d) if c.rank == 0 else (b, 0)
        specs[tag] = (a, b, d)
        formats.update((b, d))
    assert all(0 <= v <= 4 for v in formats)
    base = [c.a[0], c.b[0]]
    wbuf = {}
    for mode in formats:
        for part in range(2):
            if not any(s[part + 1] == mode for s in specs.values()):
                continue
            wbuf[part, mode] = p.weights(base[part], mode)
    weight = {}
    xs = {}

    def route(tag):
        return p.gate(
            c, p.expand(c, specs[tag][0]), weight[tag], specs[tag], quant=True
        )

    def op(tag):
        return p.gate(c, xs[specs[tag][0]], weight[tag], specs[tag])

    def counters(tag):
        ref = route(tag)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        val = route(tag)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        assert all(torch.equal(a, b) for a, b in zip(ref, val))

    r["specs"] = specs
    for tag, (a, b, d) in specs.items():
        if a not in xs:
            x, s = xs[a] = p.expand(c, a)
            logical = (
                x.view(32, 32768, 64).transpose(0, 1).reshape(32768, 2048) if a else x
            )
            assert torch.equal(logical, c.x) and torch.equal(s, c.s)
        weight[tag] = (wbuf[0, b], wbuf[1, d])
        y = p.gate(c, xs[a], weight[tag], specs[tag], r["resource"].setdefault(tag, {}))
        assert torch.equal(y.view(torch.int16), c.z.view(torch.int16)), tag
        q, t = route(tag)
        assert torch.equal(q, c.q) and torch.equal(t, c.t), tag
    if args.counters:
        counters(args.specs.split(",")[-1])
        return r
    for key, fn in [("single", op), ("bench", route)]:
        r[key] = m.paired({tag: partial(fn, tag) for tag in specs}, args.repeats)
    r["broadcast"] = m.paired(
        {str(a): partial(p.expand, c, a) for a in xs}, args.repeats
    )
    if args.cold:
        r["prepack_single_shard"] = m.paired(
            {str(a): partial(p.weights, base[0], a) for a in formats if a}, 9
        )
    print(
        c.rank,
        c.chunk,
        {k: round(v["ms"], 5) for k, v in r["bench"].items()},
        flush=True,
    )
    return r


if __name__ == "__main__":
    p0 = m.arguments()
    p0.add_argument("--specs", default="011,022,033,044,100,111,122")
    p0.add_argument("--cold", action="store_true")
    p0.add_argument("--remote-only", action="store_true")
    p0.add_argument("--counters", action="store_true")
    a = p0.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, a.chunks.split(",")):
            rows.append(test(tt.case(a.rank, ch), a))
            m.dump(rows)
