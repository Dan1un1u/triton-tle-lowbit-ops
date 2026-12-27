"""Same real activation, same Down. Include independent full expert validation for each survivor."""

from functools import partial
import torch
import micro as m
import scale_ladder as sl
import reference as ref
import down_store
from mlp_kernels import _finish_packed


def production(y):
    q = torch.empty_like(y, dtype=torch.int8)
    s = torch.empty(len(q), device=q.device, dtype=torch.float32)
    _finish_packed[(len(q) // 2,)](y, q, s, 2, num_warps=2, enable_fp_fusion=False)
    return q, s


def eval_one(c, lut, table, a):
    z = sl.apply(c.g, table, False)
    shifted = sl.apply(c.g, table, True)
    tests = {"packed": partial(production, z)}
    act = {
        "silu": partial(sl.apply, c.g, table, False),
        "table": partial(sl.apply, c.g, table, True),
    }
    assert torch.equal(z, shifted)
    assert torch.equal(production(z)[0], c.q)
    row = m.describe(c)
    row["packed"] = a.packed
    row["lut_match"] = True
    row["act"] = m.paired(act, a.repeats)
    checks = row["checks"] = {}
    print("RESULT", c.layer, "silu", [(k, v["ms"]) for k, v in row["act"].items()])
    for i in range(8):
        name = str(i)
        fn = tests[name] = partial(sl.packed_quant if a.packed else sl.quant, z, lut, i)
        q, s = fn()
        d = down_store.launch(c, q, s, c.routes, c.counts)
        o = m.reduce(c, d)
        qr, sr = sl.torch_ref(z.float(), i)
        hidden = q.float() * s[:, None]
        baseline = c.q.float() * c.s[:, None]
        # Compute routed squared error before mixing. Worst expert is reported separately.
        err = (d.float() - c.y.float()).square().sum(1)[c.routes.long()]
        denom = c.y.float().square().sum(1)[c.routes.long()]
        norms = torch.stack([err, denom], 1).cpu()
        ratios = []
        start = 0
        for e, count in enumerate(c.sizes.flatten().tolist()):
            if count > 0:
                nums = norms[start : start + count].sum(0)
                ratios.append((ref.l2(nums.tolist()), e))
                start += count
        assert start == 65536
        obj = checks[name] = dict(
            same_code=int((q != qr).sum()),
            same_scale=ref.compare(s, sr),
            same_swiglu_l2=ref.compare(hidden, qr.float() * sr[:, None]),
            changed=int((q != c.q).sum()),
            act_l2=ref.compare(hidden, baseline),
            down_l2=ref.compare(d, c.y),
            route_l2=ref.compare(o, c.out),
            worst=max(ratios),
        )
        if a.verify:
            obj["same_reference"] = ref.verify(
                c, variant=(q, s, d, o), quantizer=partial(sl.torch_ref, mode=i)
            )
        print(
            "CHECK", i, obj["changed"], obj["same_code"], obj["route_l2"], obj["worst"]
        )
    row["timings"] = m.paired(tests, a.repeats)
    print(
        "RESULT", "quant", [(k, round(t["ms"], 5)) for k, t in row["timings"].items()]
    )

    def chain(qfn):
        q, s = qfn()
        return m.reduce(c, down_store.launch(c, q, s, c.routes, c.counts))

    row["with_down"] = m.paired(
        {k: partial(chain, f) for k, f in tests.items()}, a.repeats
    )
    print(
        "RESULT", "down", [(k, round(t["ms"], 5)) for k, t in row["with_down"].items()]
    )
    return row


def main():
    p = m.arguments()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--packed", action="store_true")
    a = p.parse_args()
    lut = sl.make_table("cuda")
    table = sl.sigmoid_table("cuda")
    rows = []
    for ch in a.chunks.split(","):
        c = m.setup(m.prepare(m.load(a.rank, int(ch))))
        rows.append(eval_one(c, lut, table, a))
        m.dump(rows)
        del c


if __name__ == "__main__":
    with torch.no_grad():
        main()
