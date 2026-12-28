"""Build the local aggregate-only T150 report. No prompts or remote log paths."""

from pathlib import Path
import argparse
from hashlib import sha256
import json
from statistics import mean
from analysis import assemble
from pooled import CAND, LOCK, stats
from profile_tables import summarize
from study_view import read

HERE = Path(__file__).resolve().parent


def op_table(root):
    group = read(root, "lAlignB0") + read(root, "lAlignB1")
    assert len(group) == 8
    table = []
    for k, label in [
        ("gate", "Gate / Up 投影"),
        ("swiglu", "SwiGLU 与动态定标"),
        ("down", "Down 含散写"),
        ("merge", "八路加权归并"),
        ("gate_act", "Gate / Up 至激活就绪"),
        ("act_down", "SwiGLU 至 Down 写回"),
        ("sorted", "排序输入就绪至本地归并"),
    ]:
        vals = []
        for q in ("fp16", "late"):
            samples = [r["bench"][k][q] for r in group]
            assert all(len(item["times"]) == 33 for item in samples)
            vals.append(mean(item["ms"] for item in samples))
        table.append([label, *vals])
    return table


def profiles(root):
    phases = {
        "prefill": [
            ("Router 与 TopK", ["routing", "topk"]),
            ("排序与分发", ["sort", "expand"]),
            ("Gate / Up 与激活", ["gate_act"]),
            ("动态定标", ["act_scale"]),
            ("Down", ["down"]),
            ("投影与发送混排", ["mixed"]),
            ("归并与编码", ["merge"]),
            ("通信与恢复", ["comm", "restore"]),
            ("核间间隔", []),
        ],
        "decode": [
            ("Router 与 TopK", ["routing", "topk"]),
            ("Gate / Up", ["gate_act"]),
            ("SwiGLU 与定标", ["act_scale"]),
            ("Down", ["down"]),
            ("归并与通信", ["merge", "comm"]),
        ],
    }
    runs = [
        ("prBase6", "冻结版"),
        ("prEP6", "通道分片"),
        ("colsTrace", "通道三段流水"),
        ("lPr", "延迟恢复"),
        ("pipeTrace", "等宽流水"),
        ("waveTrace", "非等宽流水"),
        ("lineTrace", "连续条带写"),
        ("wideTrace", "256 行拼尾"),
        ("scaleTrace", "FP16 暂存"),
        ("mixTrace", "半量副本"),
        ("wireTrace", "BF16 传输"),
    ]
    result = {
        key: dict(labels=[name for name, _ in parts], ranks=[[], []])
        for key, parts in phases.items()
    }
    for tag, label in runs:
        if not (root / (tag + ".json")).exists():
            continue
        for i, z in read(root, tag).items():
            rev = summarize(z)
            for phase, parts in phases.items():
                v = rev[phase]
                vals = [
                    sum(v["ms"][k] for k in keys) if keys else v["gap"]
                    for _, keys in parts
                ]
                assert abs(sum(vals) - v["span"]) < 0.005, (
                    phase,
                    label,
                    vals,
                    v["span"],
                )
                result[phase]["ranks"][int(i)].append(
                    dict(label=label, span=v["span"], values=vals)
                )
    return result


def make(root, aggregate=None):
    if aggregate:
        merged = json.loads(aggregate.read_bytes())
        assert merged["source_verified"] and merged["inputs"] == 1440
        panels = merged["results"]
        names = merged["methods"]
        hashes = {k: v["head"] for k, v in merged["audits"].items()}
    else:
        dims, rows = assemble([read(root, "finalrep384"), read(root, "isolatedrep384")])
        records = [
            ("rep", d, b, s, {key: vec[j] for key, vec in rows.items()})
            for j, (b, s, d) in enumerate(dims)
        ]
        names = [CAND]
        panels = {"rep": stats(records, names, 20000, 261228)}
        for i, domain in enumerate(("hotpot", "squad", "lookup")):
            panels["rep_" + domain] = stats(
                [row for row in records if row[1] == domain], names, 20000, 261245 + i
            )
        hashes = {CAND: LOCK}
    primary = CAND
    hold_primary = None
    if aggregate and "hold_controls" in merged:
        head = read(root, merged["hold_controls"])[0]["manifest"]["head"]
        (hold_primary,) = (k for k in names if hashes[k] == head)
    if aggregate and "primary_controls" in merged:
        primary = next(
            k
            for k in names
            if merged["audits"][k]["head"]
            == read(root, merged["primary_controls"])[0]["manifest"]["head"]
        )
        assert len(names) > 1
    check = read(root, "late384_audit")
    assert check["head"] == hashes[CAND] == LOCK
    intervals = (
        panels["rep"]["board_bootstrap"][primary]["bf16"]["wall_s"]
        if "board_bootstrap" in panels["rep"]
        else check["sets"]["rep"]["board_bootstrap"]["bf16"]["wall_s"]
    )
    assert (
        abs(
            intervals["ratio"]
            - panels["rep"]["paired"][primary + "_vs_bf16"]["wall_s"]["ratio"]
        )
        < 1.0e-6
    )
    data = read(root, "panel_report")
    correct = {}
    for tag in (
        "lateP",
        "lateQ",
        "waveP",
        "tailP",
        "mixP",
        "wireP",
        "lineP",
        "guardP",
        "earlyP",
        "calP",
        "colsP",
        "wideP",
        "wideEarlyP",
        "wideHalfP",
    ):
        if tag not in data:
            continue
        p = data[tag]["tp"]
        correct[tag] = [
            p["torch_chain"]["max_layer_l2"],
            p["frozen"]["max_layer_l2"],
            p["frozen"]["worst_token_chunk_layer_row"][0],
        ]
    pairs = read(root, "transport_report")["paired"]
    local = {
        tag: {
            key: r[key]
            for key in ("n", "base", "same_tokens", "prefill_s", "decode_s", "wall_s")
        }
        for tag, r in pairs.items()
    }
    memory = read(root, "mirror_report")["modes"]
    if (root / "wide_memory.json").is_file():
        memory.update(read(root, "wide_memory")["modes"])
    footprint = None
    if primary == "cols3":
        footprint = read(root, "columns_capacity")
        assert all(hashes[k] == v for k, v in footprint["sources"].items())
        assert footprint["audit_sha256"] == sha256(aggregate.read_bytes()).hexdigest()
    return dict(
        footprint=footprint,
        names=names,
        hashes=hashes,
        panels=panels,
        interval=intervals,
        primary=primary,
        hold_primary=hold_primary,
        profile=profiles(root),
        ops=op_table(root),
        valid=correct,
        paired=local,
        memory=memory,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "evidence")
    p.add_argument("--audit", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    d = make(a.root, a.audit)
    raw = json.dumps(d, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    assert "input_hash" not in raw and "output_hash" not in raw and "</" not in raw
    t = (HERE / "results_template.html").read_text(encoding="utf8")
    assert t.count("__DATA__") == 1
    a.output.write_text(t.replace("__DATA__", raw), encoding="utf8")
    print(a.output, len(raw))
