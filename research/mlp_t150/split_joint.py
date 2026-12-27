import torch
import json
from torch.nn.functional import linear
from pathlib import Path
import micro as m
import top8
from router_bench import run
from router_split import combined, partials


def main():
    p = m.arguments()
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--window", action="store_true")
    a = p.parse_args()
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    report = {}
    for ch in a.chunks.split(","):
        c = m.load(a.rank, int(ch))
        w = layers[c.layer]["router_weight"].cuda()
        x = c.x[: a.rows]
        ref = torch.cat([linear(xx, w) for xx in x.split(1)])

        def old(xx, mode):
            logits = linear(xx, w)
            return logits, *run(logits, mode)

        wref, kref = run(ref, "torch")
        fn = top8.combined if a.window else combined
        y, pred, ids = [torch.cat(t) for t in zip(*(fn(xx, w) for xx in x.split(1)))]
        result = dict(
            rows=len(y),
            logits=int((ref != y).sum()),
            ids=int((kref != ids).sum()),
            weights=int((pred != wref).sum()),
        )
        print("CHECK", ch, result)
        sample = x[:1]
        ops = dict(
            frozen=lambda: old(sample, "torch"),
            matched=lambda: old(sample, "matched2"),
            joint=lambda: combined(sample, w),
            split=lambda: partials(sample, w),
            projection=lambda: linear(sample, w),
        )
        if a.window:
            ops["window"] = lambda: top8.combined(sample, w)
        timings = m.paired(ops, a.repeats, inner=12)
        us = {k: round(t["ms"] * 1000, 4) for k, t in timings.items()}
        print("RESULT", ch, us)
        report[ch] = dict(measurements=timings, checks=result, us=us)
        Path("/reports/rows.json").write_text(json.dumps(report))
        assert not any(result[k] for k in ["logits", "ids", "weights"])


if __name__ == "__main__":
    main()
