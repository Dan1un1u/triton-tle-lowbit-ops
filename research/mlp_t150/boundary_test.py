"""Enumerate BF16 sigmoid-sensitive product boundaries independently of model data."""

import torch
import rounding as rr
import micro as m


def main():
    m.arguments().parse_args()
    dev = torch.device("cuda")
    x = rr.domain(dev)
    fast = rr.unary(x, 0)
    target = rr.make_table(dev)
    # Exact scaling by powers of two preserves the mantissa within normal range.
    p = (torch.arange(128, dtype=torch.int32, device=dev) << 16 | 0x3F800000).view(
        torch.float32
    )
    match = (fast[:, None] * p[None, :]).bfloat16() == (
        target[:, None] * p[None, :]
    ).bfloat16()
    valid = x.isfinite() & (x.float().abs() < 1e6)
    rows = []
    for j, k in ((~match) & valid[:, None]).nonzero().tolist():
        rows.append(
            dict(
                index=j,
                code=hex(j),
                gate=float(x[j]),
                up=k,
                diff=int(target[j].view(torch.int32) - fast[j].view(torch.int32)),
            )
        )
    print("RESULT", rows)
    m.dump(rows)


if __name__ == "__main__":
    main()
