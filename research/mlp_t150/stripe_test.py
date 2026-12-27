"""Compare both edges of the Down output allocation with identical logical values."""

from functools import partial
import torch
import micro as m
import stripe
import tp_float as fp
import down_store
from candidate import activation


def test(args, c):
    plan = down_store.split(c.counts, 256)
    q, s = activation(c, c.ec, c.es, c.counts, torch.bfloat16, "dual_square", plan, 2)
    p0 = partial(
        down_store.launch, c, q, s, c.routes, c.counts, 256, 256, 64, 16, 2, plan=plan
    )

    def e0(x):
        return fp.send(x, c.weights, 2, 32)

    ref = p0()
    gold = e0(ref)
    bench = {}
    res = {}
    seq = args.specs.split(",")
    if args.counters:
        assert (
            len(seq) <= args.group
            and len(args.chunks.split(",")) == len(args.scenarios.split(",")) == 1
        )
    details = []
    for start in range(0, len(seq), args.group):
        ops = {"d_base": p0, "e_base": partial(e0, ref), "full_base": lambda: e0(p0())}
        for name in seq[start : start + args.group]:
            fields = tuple(map(int, name.split("x")))
            stripe_size, style, order = fields[:3]
            b, w = fields[3:5] if len(fields) > 3 else (512, 4)
            opt = fields[5] if len(fields) > 5 else 0
            stream = ".cs" if opt & 1 else ""
            r = res[name] = {}
            down = partial(
                stripe.project,
                c,
                q,
                s,
                c.routes,
                plan,
                stripe_size,
                style,
                order,
                stream,
                bool(opt & 2),
            )
            send = partial(
                stripe.encode,
                w=c.weights,
                inv=c.inv,
                stripe=stripe_size,
                style=style,
                block=b,
                warps=w,
            )
            raw = down(res=r)
            out = stripe.restore(raw, c.inv, stripe_size, style)
            wire = send(raw, res=r)
            mismatches = [int((ref != out).sum()), int((wire != gold).sum())]
            print("CHECK", name, mismatches, flush=True)
            assert mismatches == [0, 0]
            r["mismatches"] = mismatches
            ops["d_" + name] = down
            ops["e_" + name] = partial(send, raw)
            ops["full_" + name] = lambda down=down, send=send: send(down())
            del out, wire
        if args.counters:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            probes = [ops["full_" + tag]() for tag in seq]
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            assert all(torch.equal(probe, gold) for probe in probes)
            return dict(
                layer=c.layer,
                rank=c.rank,
                chunk=c.chunk,
                scenario=c.scenario,
                resources=res,
            )
        result = m.paired(ops, args.repeats)
        details.append(result)
        base = result["full_base"]["ms"]
        for name in ["base"] + seq[start : start + args.group]:
            record = [round(result[k + name]["ms"], 6) for k in ("d_", "e_", "full_")]
            bench[name] = record + [round(base - record[-1], 6)]
        print(
            "RESULT",
            c.layer,
            start,
            sorted(bench.items(), key=lambda kv: -kv[1][-1])[:4],
            flush=True,
        )
        del ops
    return dict(
        layer=c.layer,
        rank=c.rank,
        chunk=c.chunk,
        scenario=c.scenario,
        bench=bench,
        groups=details,
        resources=res,
    )


def main():
    p = m.arguments()
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--counters", action="store_true")
    p.add_argument(
        "--specs",
        default=",".join(
            f"{s}x{style}x0" for s in (256, 512, 1024, 2048) for style in range(6)
        ),
    )
    args = p.parse_args()
    rows = []
    for case in args.scenarios.split(","):
        for k in args.chunks.split(","):
            rows.append(test(args, m.prepare(m.load(args.rank, int(k), case))))
            m.dump(rows)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
