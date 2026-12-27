"""Build a portable, offline readout from small aggregate studies. Never embed per-request rows."""

import argparse
import json
from statistics import mean
from pathlib import Path

HERE = Path(__file__).resolve().parent

PHASES = {
    "prefill": [
        ("Router 与 TopK", ("routing", "topk")),
        ("排序与分块", ("sort",)),
        ("展开与尺度", ("expand",)),
        ("Gate/Up、SwiGLU 与定标", ("gate_act", "act_scale")),
        ("Down", ("down",)),
        ("加权归并与编码", ("merge",)),
        ("TP 通信与还原", ("comm", "restore")),
        ("核间间隔", ()),
    ],
    "decode": [
        ("Router 与 TopK", ("routing", "topk")),
        ("Gate/Up", ("gate_act",)),
        ("SwiGLU 与定标", ("act_scale",)),
        ("Down", ("down",)),
        ("加权归并与 TP", ("merge", "comm")),
    ],
}


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def profile(data):
    output = {}
    for phase, parts in PHASES.items():
        rows = output[phase] = {}
        for rank in ("0", "1"):
            values = []
            for key in ("prBase6", "prEP6"):
                d = data["arms"][key][rank][phase]
                v = [sum(d["ms"][k] for k in ks) if ks else d["gap"] for _, ks in parts]
                assert abs(sum(v) - d["span"]) < 0.002
                values.append(dict(span=d["span"], values=v))
            rows[rank] = dict(labels=[label for label, _ in parts], runs=values)
    return output


def extracts(folder):
    align = read(folder, "alignSq0") + read(folder, "alignSq1")
    assert len(align) == 8
    summary = []
    for edge, title in (
        ("gate", "独立 Gate/Up"),
        ("swiglu", "独立 SwiGLU 与定标"),
        ("down", "独立 Down"),
        ("gate_act", "Gate/Up 至定标"),
        ("act_down", "SwiGLU 至 Down"),
        ("sorted", "已排序输入至加权归并"),
        ("post_topk", "TopK 完成至加权归并"),
    ):
        a = [x["bench"][edge] for x in align]
        times = [
            mean(r[v]["ms"] for r in a) if all(v in r for r in a) else None
            for v in ("vendor_fp16", "frozen", "dual_square")
        ]
        summary.append([title, *times])
    return summary


def data_pack(folder, extra):
    robust = read(folder, "robustness")
    assert robust["unique_inputs"] == 736
    out = dict(
        profile=profile(read(folder, "profile_summary")),
        operators=extracts(folder),
        clock=robust["main"]["shard_bootstrap"]["bf16"]["wall_s"],
        retrieval=robust["retrieval"]["by_format"],
        cohorts={},
    )
    for key, n in (("rep", 384), ("hold", 64), ("retr", 288)):
        src = read(folder, key + ("_with_safe" if extra else "_report"))
        assert src["n"] == n and src["method"]["rounds"] == 20000
        out["cohorts"][key] = src
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=HERE / "evidence")
    p.add_argument("--without-safe", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    payload = json.dumps(
        data_pack(a.dir, not a.without_safe),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    html = (HERE / "study_template.html").read_text(encoding="utf8")
    assert html.count("__STUDY_JSON__") == 1
    a.output.write_text(html.replace("__STUDY_JSON__", payload), encoding="utf8")
    print(a.output, a.output.stat().st_size)


if __name__ == "__main__":
    main()
