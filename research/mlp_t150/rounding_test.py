from functools import partial

import torch
import reference as ref
import rounding as rr
import micro as m
from decode_test import data


def evaluate_domain(dev):
    # All finite BF16 gate values. Multiplication by the Up mantissa is
    # sensitive to its low bits, so also test the 128 possible mantissas.
    x = rr.domain(dev)
    t = rr.make_table(dev)
    valid = x.isfinite() & (x.float().abs() < 1.0e6)
    pos = (torch.arange(128, dtype=torch.int32, device=dev) << 16 | 0x3F800000).view(
        torch.float32
    )
    results = {}
    for k in range(4):
        s = rr.unary(x, k)
        z = s[valid]
        y = t[valid]
        results[k] = dict(
            total=len(z),
            fp32=int((z != y).sum()),
            bf16=int(
                (
                    (z[:, None] * pos[None, :]).bfloat16()
                    != (y[:, None] * pos[None, :]).bfloat16()
                ).sum()
            ),
        )
    return results


def main():
    a = m.arguments().parse_args()
    c = data(a.rank, False)
    device = c[0].gate.device
    report = dict(domain=evaluate_domain(device), rows={}, rank=a.rank)
    print("CHECK", report["domain"])
    table = rr.make_table(device)
    g = torch.cat([d.gate for d in c])
    torch.manual_seed(300 + a.rank)
    rnd = torch.randn((65536, 768), dtype=torch.float32, device=device)
    rnd[:, 384:] *= torch.linspace(0.01, 4, len(rnd), device=device)[:, None]
    for case, x in [("real", g), ("dense_random", rnd.bfloat16())]:
        refq, refs = ref.quant(ref.activate(x))
        for k in range(5):
            q, s = rr.apply(x, k, lut=table)
            report["rows"][case + "_" + str(k)] = dict(
                unequal_code=int((q != refq).sum()),
                unequal_scales=int((s != refs).sum()),
                q_l2=ref.compare(q, refq),
                restored=ref.compare(
                    q.float() * s[:, None], refq.float() * refs[:, None]
                ),
            )
    print("CHECK", report["rows"])

    def run(fn):
        return [fn(d.gate) for d in c]

    functions = {"original": partial(run, m.swiglu_int8)}
    for k in (0, 1, 2, 3, 4):
        for w in (1, 2, 4):
            functions[f"{k}_{w}"] = partial(
                run, partial(rr.apply, mode=k, warps=w, lut=table)
            )
    report["bench"] = m.paired(functions, a.repeats, inner=4)
    print(
        "RESULT",
        [(k, round(v["ms"] * 1000.0 / len(c), 4)) for k, v in report["bench"].items()],
    )
    m.dump(report)


if __name__ == "__main__":
    main()
