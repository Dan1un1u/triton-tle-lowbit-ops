"""To avoid sampling away a rare tie, only time the original row and verify all rows."""

import torch
from torch.nn.functional import linear
from pathlib import Path
import json
from router_split import partials, finish
import micro as m
from project_verify import summary


def main():
    p = m.arguments()
    p.add_argument("--rows", type=int, default=2048)
    a = p.parse_args()
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    table = {}
    for chunk in a.chunks.split(","):
        d = m.load(a.rank, int(chunk))
        w = layers[d.layer]["router_weight"].cuda()
        x = d.x[: a.rows].contiguous()
        line = x[:1]
        ref = torch.cat([linear(t, w) for t in x.split(1)])
        report = {}
        ops = {"vendor": lambda: linear(line, w)}
        for bn, bk, stride, warps in [
            (16, 128, False, 1),
            (16, 32, False, 1),
            (16, 32, True, 1),
            (16, 64, False, 1),
            (16, 128, False, 2),
            (32, 128, False, 2),
        ]:
            tag = f"{bn}x{bk}s{int(stride)}w{warps}"
            ops[tag] = lambda bn=bn, bk=bk, stride=stride, warps=warps: partials(
                line, w, bn, bk, stride, warps
            )
            splits = partials(x, w, bn, bk, stride, warps)
            vals = {}
            for mode in (0, 1, 2):
                y = finish(splits, mode)
                vals[mode] = summary(ref, y)
            report[tag] = vals
            print("CHECK", chunk, tag, [(u["diff"], u["ids"]) for u in vals.values()])
        times = m.paired(ops, a.repeats, inner=16)
        us = {k: round(t["ms"] * 1000, 4) for k, t in times.items()}
        print("RESULT", chunk, us)
        table[chunk] = dict(errors=report, us=us, rows=len(ref))
        Path("/reports/rows.json").write_text(json.dumps(table))


if __name__ == "__main__":
    main()
