import argparse
import json
import torch
from pathlib import Path
import micro as m
import router_projection as rp
from torch.nn.functional import linear


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int)
    p.add_argument("--tcu", action="store_true")
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    test = [
        (d["x"].cuda(), d["router_weight"].cuda(), d["logits"].cuda())
        for d in layers
        if "router_weight" in d
    ]
    for x, w, y in test:
        assert torch.equal(linear(x, w), y)
    if a.counters:
        x, w, y = test[0]
        rp.apply(x, w, 1, 2048, 1, False)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        linear(x, w)
        rp.apply(x, w, 1, 2048, 1, False)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    cfg = [
        (1, 2048, 1),
        (1, 1024, 1),
        (1, 512, 1),
        (2, 512, 1),
        (1, 256, 1),
        (1, 128, 1),
        (1, 64, 1),
        (2, 256, 1),
        (2, 128, 1),
        (2, 2048, 2),
        (1, 2048, 2),
        (1, 2048, 4),
        (2, 2048, 4),
        (1, 1024, 2),
        (1, 512, 2),
        (2, 512, 2),
        (4, 256, 2),
    ]
    if a.tcu:
        cfg = [(16, 64, 1), (16, 128, 1), (16, 256, 2), (16, 256, 4), (32, 128, 2)]
    ops = {"frozen": lambda: [linear(x, w) for x, w, _ in test]}
    report = {}
    for bn, bk, warps in cfg:
        key = f"{bn}x{bk}w{warps}"
        fn = ops[key] = lambda bn=bn, bk=bk, warps=warps: [
            rp.apply(x, w, bn, bk, warps, a.tcu) for x, w, _ in test
        ]
        pred = torch.cat(fn())
        ref = torch.cat([q[-1] for q in test])
        report[key] = dict(
            mismatch=int((pred != ref).sum()),
            max=float((pred.float() - ref).abs().max()),
        )
    stats = m.paired(ops, 47, inner=8)
    us = {k: round(v["ms"] * 1000 / len(test), 4) for k, v in stats.items()}
    print("RESULT", us)
    print("CHECK", [(k, v["mismatch"]) for k, v in report.items()])
    Path("/reports/rows.json").write_text(
        json.dumps(dict(rank=a.rank, diff=report, raw=stats, us=us))
    )


if __name__ == "__main__":
    main()
