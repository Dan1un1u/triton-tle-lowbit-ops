"""Audit a fresh protected-PV C8 timing with no dependence on old JSONs."""

import argparse
import json
import math
from pathlib import Path
from random import Random
from statistics import median

import audit
import guard_policy
import layer_order
import phase_pages
import wave_study

# These are point estimates from 4e3b8b9, research/pv_quant/WINDOWS.md.
# Use only to budget time. Their sampling uncertainty is not available here.
GOALS = {
    "prefill_s": 4.31020 / 3.90311,
    "wall_s": 6.17253 / 5.76380,
    "32768": 20.70349 / 17.67914,
}
STAGES = {"prefill_s": "Prefill", "decode_s": "Decode", "wall_s": "整请求"}


def pair(xs, ys, metric):
    """Resample whole pairs for the ratio of medians, never individual arms."""
    n = len(xs)
    assert n == len(ys) and n > 1 and all(0 < x < math.inf for x in [*xs, *ys])
    x, y = median(xs), median(ys)
    assert metric in STAGES or metric in ("16384", "24576", "32768")
    seed = Random(421891)
    ratios = []
    for _ in range(5000):
        ix = seed.choices(range(n), k=n)
        ratios.append(median(xs[i] for i in ix) / median(ys[i] for i in ix))
    ratios.sort()
    r = {
        "n": n,
        "left_ms": x,
        "candidate_ms": y,
        "ratio": x / y,
        "ci95_ratio": [ratios[125], ratios[4875]],
        "faster_pairs": sum(a > b for a, b in zip(xs, ys)),
    }
    if metric in GOALS:
        r.update(tiangai_point=GOALS[metric], needed_ms=y - x / GOALS[metric])
    return r


def checked(d, ops):
    cfg = d["pv"]
    assert cfg["thresholds"] == "orbit" and cfg["outer_eight"]
    assert not any(
        cfg.get(k)
        for k in ("observe_segments", "observe_decode", "choice_probe", "guard_grid")
    )
    assert len(d["samples"]) == 24
    phase_pages.validate(cfg)
    assert guard_policy.checked(cfg) == list(guard_policy.OUTER_EIGHT)
    observed = {x["config"]["standalone_context"]: x for x in ops}
    assert len(ops) == 3 and set(observed) == {16384, 24576, 32768}
    summary = audit.model(d, observed[32768], observed[16384])
    trial = cfg.get("vector_trial")
    label = "trial" if trial else "guard"
    backup = ["frozen", "inner16"] + (["guard"] if trial else [])
    report = {
        "board": d["physical_board"],
        "devices": d["physical_devices"],
        "target": label,
        "object": trial or summary["sha"],
    }
    for base in backup:
        report[base] = {
            k: pair(*([z[m][k] * 1000 for z in d["samples"]] for m in (base, label)), k)
            for k in STAGES
        }
        if base != "frozen":
            for x in report[base].values():
                x.pop("tiangai_point", None)
                x.pop("needed_ms", None)
    if ops:
        assert len(ops) == 3
        detail = {}
        for op in ops:
            c = op["config"]
            ctx = str(c["standalone_context"])
            mid = ctx == "16384"
            assert ctx in ("16384", "24576", "32768") and ctx not in detail
            assert op["completed"] and c["layer_order"] and c["advance_tiles"]
            assert c["mid"] == mid and c["wide"] == mid and c["overlap"] == mid
            assert c["board"] == report["board"] and not c.get("diagnose")
            phase_pages.validate(c)
            for prop in (
                "threshold_sha256",
                "center_sha256",
                "page_source",
                "threshold_source",
            ):
                assert c[prop] == cfg[prop]
            names = c.get("vector_study", [])
            base = "f16" if mid else "s8"
            assert op["sha256"][base] == audit.BASE[ctx]
            assert (
                op["sha256"]["inner16"] == cfg["inner_mid_sha" if mid else "inner_sha"]
            )
            assert op["sha256"]["pv8"] == cfg["mid_sha" if mid else "sha"]
            plans = layer_order.policies(base, names)
            name = "guard"
            if trial:
                wave_study.verify(c)
                spec = trial["phase16" if mid else "phase"]
                assert (
                    spec["name"] in names and op["sha256"][spec["name"]] == spec["sha"]
                )
                name = "guard_" + spec["name"]
            detail[ctx] = {}
            for rank in ("0", "1"):
                run = op["ranks"][rank]
                if trial:
                    assert run["stats"][spec["name"]]["same_orbit"]
                    for k in ("normal", "stress", "boundary"):
                        assert run[k][spec["name"]]["same_orbit"]
                for k in (base, "pv8", "inner16"):
                    assert run["stats"][k]["repeat"]
                raw = run["layer_order"]
                layer_order.check(raw, plans, c["layer_order"])
                values = raw["sequence_ms"]
                detail[ctx][rank] = pair(
                    [x / 48 for x in values[base]], [x / 48 for x in values[name]], ctx
                )
        report["ordered"] = detail
    return report


def markdown(r):
    yield f"物理板 {r['board']}，逻辑设备 {r['devices']}，候选 `{r['target']}`。"
    yield ""
    yield "| 同场项目 | 冻结 C8，ms | 候选，ms | 加速比 | 配对 95% 区间 | 更快轮数 | 追平天垓还需节省，ms |"
    yield "|---|---:|---:|---:|---|---:|---:|"

    def show(title, v):
        a, b = v["ci95_ratio"]
        gap = f"{v['needed_ms']:+.4f}" if "needed_ms" in v else "—"
        return (
            f"| {title} | {v['left_ms']:.4f} | {v['candidate_ms']:.4f} | "
            f"{v['ratio']:.4f}× | [{a:.4f}, {b:.4f}] | {v['faster_pairs']}/{v['n']} | {gap} |"
        )

    for ctx, values in sorted(r.get("ordered", {}).items()):
        for rank, v in values.items():
            yield show(f"{int(ctx) // 1024}K 单层均值，rank {rank}", v)
    for k, title in STAGES.items():
        yield show(title, r["frozen"][k])
    yield ""
    yield "| 整模阶段 | 全 FP16 PV，ms | 候选，ms | 节时，ms | 加速比 | 配对 95% 区间 | 更快轮数 |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for k, title in STAGES.items():
        v = r["inner16"][k]
        a, b = v["ci95_ratio"]
        left, right = v["left_ms"], v["candidate_ms"]
        yield (
            f"| {title} | {left:.4f} | {right:.4f} | {left - right:+.4f} | "
            f"{v['ratio']:.4f}× | [{a:.4f}, {b:.4f}] | {v['faster_pairs']}/{v['n']} |"
        )
    yield ""
    yield "第二张表基准仍是 W8A8 模型，全部长块执行 FP16 PV。节时为两臂中位数之差。"
    yield "加速比为两臂各自中位数的比值。负的节时缺口表示已超过对照点。区间仅反映本轮配对波动。整模输出轨迹固定，任务质量需另测。"


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    a = argparse.ArgumentParser()
    a.add_argument("model", type=Path, help="untraced paired c8-result.json")
    a.add_argument(
        "--ordered",
        type=Path,
        nargs=3,
        required=True,
        help="three layer-order report.json files",
    )
    a.add_argument("--json", action="store_true")
    args = a.parse_args()
    summary = checked(audit.load(args.model), [audit.load(p) for p in args.ordered])
    print(
        json.dumps(summary, ensure_ascii=False, indent=2)
        if args.json
        else "\n".join(markdown(summary))
    )


if __name__ == "__main__":
    main()
