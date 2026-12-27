"""Check all real rank-local Decode routes in four layers and stress the same exact kernels."""

import json
import argparse
from pathlib import Path
import torch
from decode_test import data, route, original, apply, merge
import decode_kernels as dk
from portable.swiglu import swiglu_int8
import micro as m
import reference as ref


def independent(xs):
    x, w, s, sw, ids = xs
    return torch.cat(
        [
            ref.project(x[row : row + 1], w[e], s[row : row + 1], sw[e])
            for j, e in enumerate(ids.reshape(-1).cpu().tolist())
            for row in ([j] if len(x) > 1 else [0])
        ]
    )


def execute(d, mode, detail=False):
    gate = apply(d.g, dk.GATE if mode == "both" else None)
    packed = swiglu_int8(gate)
    down = apply(route(d, False, packed), dk.DOWN if mode != "frozen" else None)
    y = merge(d, down)
    return [gate, *packed, down, y] if detail else y


def verify(d, mode):
    a = execute(d, mode, True)
    g = independent(d.g)
    q, s = ref.quant(ref.activate(g))
    y = independent(route(d, False, (q, s)))
    result = (
        (y.float() * d.weights.float().reshape(-1, 1)).sum(0).bfloat16().reshape_as(d.y)
    )
    report = {}
    for name, cand, old, expected in zip(
        ["gate", "codes", "scale", "down", "merged"],
        a,
        [d.gate, *d.h, d.down, d.y],
        [g, q, s, y, result],
    ):
        exp = expected.reshape_as(cand)
        assert torch.equal(cand, old), (d.layer, name)
        worst = max((ref.compare(x, t), e) for e, (x, t) in enumerate(zip(cand, exp)))
        report[name] = {
            "byte_equal": torch.equal(cand.view(torch.uint8), old.view(torch.uint8)),
            "relative_l2": ref.compare(cand, exp),
            "worst_route": worst,
        }
        assert (
            report[name]["byte_equal"]
            and report[name]["relative_l2"] < 0.01
            and worst[0] < 0.01
        ), report
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--repeats", default=51, type=int)
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    stages = {}
    for scenario in ["real", "zero", "extreme", "tail"]:
        cases = data(a.rank, False, scenario=scenario)
        if a.counters:
            d = cases[-1]
            for mode in ("frozen", "down"):
                execute(d, mode)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for mode in ("frozen", "down"):
                execute(d, mode)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        v = stages[scenario] = {}
        v["checks"] = [
            dict(layer=d.layer, ids=d.ids.flatten().tolist(), values=verify(d, "down"))
            for d in cases
        ]
        print(
            "CHECK",
            scenario,
            "max",
            max(n["relative_l2"] for c in v["checks"] for n in c["values"].values()),
        )
        if scenario == "real":
            ops = {
                "frozen": lambda: [execute(d, "frozen") for d in cases],
                "new_down": lambda: [execute(d, "down") for d in cases],
                "both": lambda: [execute(d, "both") for d in cases],
                "gemv": lambda: [original(d.d) for d in cases],
                "contracted": lambda: [apply(d.d, dk.DOWN) for d in cases],
                "swiglu": lambda: [swiglu_int8(d.gate) for d in cases],
                "merge": lambda: [merge(d, d.down) for d in cases],
            }
            v["timing"] = m.paired(ops, a.repeats, inner=6)
            v["us"] = {
                k: round(q["ms"] * 1000 / len(cases), 4) for k, q in v["timing"].items()
            }
            print("RESULT", a.rank, v["us"])
        Path("/reports/rows.json").write_text(
            json.dumps(dict(rank=a.rank, stages=stages))
        )
    print("CHECK", "passed")


if __name__ == "__main__":
    main()
