"""Measure splitting the router on real post-Norm hidden states, independent of expert GEMMs."""

import json
from pathlib import Path
import torch
from torch.nn.functional import linear
from decode_routing import matched
import micro as m


def routing(hidden, weight):
    out = linear(hidden, weight)
    return out, *matched(out, 2)


def compare(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    return int(
        (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum()
    )


def main():
    a = m.arguments().parse_args()
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", map_location="cpu", weights_only=True
    )
    report = {}
    for ch in a.chunks.split(","):
        c = m.load(a.rank, int(ch))
        w = layers[c.layer]["router_weight"].cuda()
        x = c.x.contiguous()
        assert (
            x.shape == (8192, 2048)
            and x.dtype == w.dtype == torch.bfloat16
            and w.shape == (128, 2048)
        )
        sl = slice(a.rank * 4096, (a.rank + 1) * 4096)
        full = routing(x, w)
        half = routing(x[sl], w)
        raw = dict(
            logits=compare(full[0][sl], half[0]),
            weights=compare(full[1][sl], half[1]),
            ids=compare(full[2][sl], half[2]),
            recorded_ids=compare(full[2], c.ids),
            recorded_weights=compare(full[1], c.weights),
        )
        ops = {}
        for name, xx, log in (("full", x, full[0]), ("half", x[sl], half[0])):
            ops[name + "_project"] = lambda xx=xx: linear(xx, w)
            ops[name + "_select"] = lambda log=log: matched(log, 2)
            ops[name + "_joint"] = lambda xx=xx: routing(xx, w)
        timings = m.paired(ops, a.repeats, inner=5)
        us = {k: round(t["ms"] * 1000, 4) for k, t in timings.items()}
        print("RESULT", ch, c.layer, raw, us)
        report[ch] = dict(
            layer=c.layer, rank=a.rank, diff_bytes=raw, us=us, times=timings
        )
        Path("/reports/rows.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
