"""Audit the arithmetic reference against an independent table of the 256 possible peaks."""

import torch
import micro as m
import tp_precision as mp


def main():
    a = m.arguments().parse_args()
    c = m.setup(m.prepare(m.load(a.rank, int(a.chunks.split(",")[0]))))
    raw = c.out.float()
    codes = torch.arange(0x7F80, dtype=torch.int32, device=raw.device).view(torch.int32)
    grid = torch.tensor(
        [(1.0 + (i % 8) / 8.0) * (2.0 ** (i // 8 - 16)) for i in range(256)],
        dtype=torch.float32,
        device=raw.device,
    )
    rows = []
    for high in (raw.abs().reshape(-1, 8).amax(1), ((codes << 16).view(torch.float32))):
        frac, exp = torch.frexp(high)
        candidate = torch.ldexp(torch.ceil(frac * 16), exp - 4).clamp(
            2.0**-16, 1.875 * (2.0**15)
        )
        reference = grid[torch.searchsorted(grid, high).clamp_max(255)]
        bitfn = (((high.view(torch.int32) + 1048575) >> 20) - 888).clamp(0, 255)
        bybits = grid[bitfn.long()]
        diff = (reference != candidate).nonzero().flatten()
        first = diff[:3]
        out = dict(
            n=len(high),
            equal_bitgrid=int((bybits != reference).sum()),
            inexact=int(diff.numel()),
            excess=int((high > candidate).sum()),
            over=int((high > grid[-1]).sum()),
            examples=torch.stack(
                (
                    high[first],
                    candidate[first],
                    reference[first],
                    frac[first],
                    exp[first].float(),
                )
            ).T.tolist(),
        )
        if len(high) == raw.numel() // 8:
            data = mp.send(c.out, c.weights, 8, 8, 8, reduce=False)
            out["kernel"] = int((data[raw.numel() :].long() != bitfn).sum())
            out["tensor_range"] = [float(high.min()), float(high.max())]
        rows.append(out)
        print("RESULT", out)
    m.dump(rows)


if __name__ == "__main__":
    main()
