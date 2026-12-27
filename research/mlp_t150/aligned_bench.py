"""Interleaved graph timing at matched MoE boundaries, no added Profile nodes."""

import torch

import micro as m
import down_store
import candidate as dev
import pipeline


def matched(c, variant):
    old = m.frozen(c)
    vendor = m.vendor(c)
    gp = down_store.split(c.counts, 256)
    dp = down_store.split(c.counts, 128)

    def produce():
        return dev.activation(c, c.ec, c.es, c.counts, torch.bfloat16, variant, plan=gp)

    def consume(q, s):
        return dev.project_down(
            c, q, s, c.routes, c.counts, torch.bfloat16, variant, plan=dp
        )

    def prepared():
        return m.reduce(c, consume(*produce()))

    def physical():
        q, s = dev.activation(c, c.ec, c.es, c.counts, torch.bfloat16, variant)
        y = dev.project_down(c, q, s, c.routes, c.counts, torch.bfloat16, variant)
        return m.reduce(c, y)

    def dynamic():
        return pipeline.invoke(c, variant)

    q, s = produce()
    assert torch.equal(q, c.q) and torch.equal(s, c.s)
    assert torch.equal(consume(q, s), c.y)
    assert all(torch.equal(fn(), c.out) for fn in (physical, prepared, dynamic))
    # A fused producer cannot separately expose a Gate or activation latency.
    # These two independent measurements are the existing unfused ABI only.
    forms = dict(
        down=lambda: consume(c.q, c.s),
        gate_act=produce,
        act_down=lambda: consume(*m.swiglu_int8(c.g)),
        sorted=prepared,
        post_topk=dynamic,
        sorted_and_plan=physical,
    )
    out = {}
    for name in (
        "gate",
        "swiglu",
        "down",
        "gate_act",
        "act_down",
        "sorted",
        "reduce",
        "post_topk",
        "sorted_and_plan",
    ):
        block = {}
        if "fp_" + name in vendor:
            block["vendor_fp16"] = vendor["fp_" + name]
        if name in old:
            block["frozen"] = old[name]
        if name in forms:
            block[variant] = forms[name]
        out[name] = block
    return out


def main():
    p = m.arguments()
    p.add_argument("--variant", default="dual_plan")
    args = p.parse_args()
    rows = []
    for ci in args.chunks.split(","):
        c = m.setup(m.prepare(m.load(args.rank, int(ci))))
        row = m.describe(c)
        row["bench"] = {}
        for name, forms in matched(c, args.variant).items():
            b = m.paired(forms, args.repeats, args.inner)
            row["bench"][name] = b
            print(
                "RESULT",
                c.rank,
                c.layer,
                name,
                {k: round(v["ms"], 6) for k, v in b.items()},
            )
        rows.append(row)
        m.dump(rows)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
