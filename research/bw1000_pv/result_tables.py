"""Regenerate the Markdown tables after re-validating archived BW1000 measurements."""

import argparse
import sys
from pathlib import Path

from audit_bundle import audit, read

ROOT = Path(__file__).resolve().parent / "evidence"
ARMS = {"bf16": "官方 AITER BF16", "native": "原生 W8A8", "frozen": "冻结 W8A8", "pv": "新候选"}
TIMES = ("prefill_s", "decode_s", "wall_s")
NAMES = ("Prefill", "Decode", "整请求")


def table(headers, rows):
    assert headers and rows and all(len(row) == len(headers) for row in rows)
    body = [headers, ["---", *(["---:"] * (len(headers) - 1))], *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in body)


def perf(summary):
    out = []
    for key, name in ARMS.items():
        speed = summary["speed"][key]
        means = [speed[k]["mean"] for k in TIMES]
        factors = [summary["speed"]["bf16"][k]["mean"] / speed[k]["mean"] for k in TIMES]
        out.append(
            [
                name,
                *[f"{x:.4f}" for x in means],
                f"{speed['wall_s']['p95']:.4f}",
                *[f"{x:.3f}×" for x in factors],
            ]
        )
    return table(["配置", *NAMES, "整请求 P95", "Prefill 比", "Decode 比", "整请求比"], out)


def score(summary):
    out = []
    for key, name in ARMS.items():
        arm = summary["quality"][key]
        out.append(
            [
                name,
                *[arm[k]["hits"] for k in ("hotpot", "squad", "lookup", "all")],
                *[f"{arm[k]['token_f1']:.2%}" for k in ("hotpot", "squad")],
                f"{arm['lookup']['fields']:.2%}",
            ]
        )
    return table(
        [
            "配置",
            "Hotpot /192",
            "SQuAD /96",
            "检索 /96",
            "全题 /384",
            "Hotpot F1",
            "SQuAD F1",
            "字段准确率",
        ],
        out,
    )


def deltas(summary):
    rows = []
    for key in ("bf16", "native", "frozen"):
        pair = summary["paired"]["pv_vs_" + key]
        speed = pair["speed"]["wall_s"]
        acc = pair["quality"]["all"]
        lo, hi = speed["ci"]
        low, high = acc["ci"]
        rows.append(
            [
                ARMS[key],
                f"{speed['ratio']:.3f}×",
                f"{lo:.3f}–{hi:.3f}",
                f"{speed['saved_ms']:.1f}",
                f"{acc['delta'] * 100:+.2f}",
                f"[{low * 100:+.2f}, {high * 100:+.2f}]",
                f"{acc['won']} / {acc['lost']}",
            ]
        )
    return table(
        ["候选相对谁", "整请求比", "95% 区间", "净省 ms", "命中率差 pp", "95% 区间 pp", "错转对 / 对转错"],
        rows,
    )


def activation(verified):
    groups = {
        "replay": "冻结实机输入",
        "live": "候选自身输入",
        "challenge": "附加输入",
        "confirmation": "独立复核",
    }
    metrics = ("same_l2", "pv_only_l2", "algorithm_l2", "actual_l2", "frozen_l2")
    rows = []
    for k, label in groups.items():
        if k not in verified:
            continue
        g = verified[k]
        rows.append(
            [
                label,
                g["count"],
                *[f"{g['metrics'][m]['maximum']:.4%}" for m in metrics],
                g["normal_rescues"],
            ]
        )
    return table(
        ["取最大 L2", "张量", "同合同", "仅 PV", "算法合计", "最终对公式", "最终对冻结", "重算组数"], rows
    )


def tail(verified):
    controls = [("FP16 尾块", verified["tail"])]
    controls.extend((f"BF16 {int(n) // 1024}K", z) for n, z in verified["real"].items())
    rows = []
    for name, d in controls:
        for mode, title in (("ready", "就绪"), ("full", "完整")):
            g = d[mode]
            rows.append(
                [
                    name + " " + title,
                    *[f"{g[k] / 1000:.3f}" for k in ("vendor_us", "original_us", "candidate_us")],
                    f"{g['speedup']:.3f}×",
                    f"{g['vs_frozen']:.3f}×",
                ]
            )
    return table(["第 47 层，毫秒", "厂商", "冻结", "候选", "对厂商", "对冻结"], rows)


def generate(root, release="b74g", level="all"):
    v = audit(root, level, release)
    parts = [
        f"# BW1000 第 {v['variant']} 版核验表",
        "实现提交 `"
        + v["source"]
        + "`。单卡、并发 1、32K 输入、128 输出、8K 分块、图配置 FULL_DECODE_ONLY。自然生成按单卡逐题配对，时延均值与 P95 均用秒，加速比用基线均值除以候选均值。",
    ]
    for index, (label, arm) in enumerate(v.get("panels", {}).items(), 1):
        d = read(root / (label + "-summary.json"))
        parts.extend([f"## 第 {index} 组，单卡 384 个请求", perf(d), score(d), deltas(d)])
        if "guard_summary" in arm:
            s = arm["guard_summary"]
            parts.append(
                f"保护范围扩大涉及 {s['affected']} 个请求，紧急重算涉及 {s['repaired']} 个。候选的 Prefill 有 {s['saved_prefill_wins']} 个比同题冻结版快。"
            )
        parts.append(
            f"[自然生成摘要](evidence/{label}-summary.json) · [逐题记录](evidence/{label}-pairs.json) · [派发回执](evidence/{label}-receipt.json)"
        )
    if level == "all":
        arms = v["replication"]["arms"]
        parts.append("## 两张卡上的生成一致性")
        parts.append(
            table(
                ["相同配置跨卡", "128 个输出 token 全同 /384", "由对变错", "由错变对"],
                [
                    [name, arms[k]["matching_128_tokens"], arms[k]["hit_to_miss"], arms[k]["miss_to_hit"]]
                    for k, name in ARMS.items()
                ],
            )
        )
        parts.append(
            "两组使用同一批题，按组分别报告。pp 表示百分点。按任务和分片在组内配对重抽样 20,000 次。区间只描述题目差异，不能证明模型质量统计等效。"
        )
    parts.extend(
        [
            "## 单算子",
            tail(v),
            "就绪边界已经准备好输入。完整边界计入定标、KV 写页、重排、恢复和回退。正式对照为 FP16 尾块。整模使用 BF16 接口。",
        ]
    )
    if level == "all" and (root / (release + "-span-receipt.json")).is_file():
        import tail_span as span

        path = lambda k: root / (release + "-" + k + ".json")
        measured = span.analyze(
            {k: path("span-" + k) for k in span.CASES},
            read(path("span-receipt")),
            read(path("capture")),
            read(path("receipt")),
        )
        assert measured == read(path("span-summary"))
        parts.append("### 额外核对 48 层，32K 尾块 FP16 完整边界")
        parts.append(
            "每层每个请求各取 11 轮图计时的中位数，算术平均以 ms 计。层之间相关，以下 144 个输入不计作新的下游评测题。"
        )

        def line(label, g):
            m = g["full"]
            return [
                label,
                *[f"{m[k + '_ms']:.3f}" for k in ("vendor", "frozen", "candidate")],
                f"{m['vs_vendor']:.3f}×",
                f"{m['slowest_vs_vendor']:.3f}×",
                f"{m['n_faster']}/{g['n']}",
                f"{g['same_l2']['maximum']:.4%}",
                f"{g['pv_only_l2']['maximum']:.4%}",
            ]

        parts.append(
            table(
                [
                    "输入",
                    "厂商",
                    "冻结",
                    "候选",
                    "对厂商",
                    "最小加速",
                    "快于冻结",
                    "最大同合同 L2",
                    "最大 PV 偏差",
                ],
                [*[line(k, measured["groups"][k]) for k in span.CASES], line("合计", measured["combined"])],
            )
        )
        parts.append(
            f"[就绪与完整边界](evidence/{release}-span-summary.json) · [来源](evidence/{release}-span-receipt.json)"
        )
    if level != "pair":
        parts.extend(
            [
                "## 逐张量相对误差",
                activation(v),
                "表中各列独立取实测最大值。每个张量覆盖 33,554,432 个元素。仅 PV 固定 QK 和指数，算法合计再含临时 K 尺度和指数变化。最终对公式使用相同物理 QKV 和浮点公式。已观测最大值不构成未知输入的理论上界。",
            ]
        )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", default="b74g")
    p.add_argument("--level", choices=("pair", "tensors", "all"), default="all")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(generate(ROOT, args.release, args.level))
