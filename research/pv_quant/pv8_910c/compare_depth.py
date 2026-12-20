"""Contrast two frozen parameter sets and the preselected final 128 questions.

The runs use the same requests, yet upstream activations may differ. Matched
activations are tested separately by shared_capture.py. Scores are never used
to choose an implementation for a layer or request.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

from audit import CTX, audit, relative, repeated, rows, score
from matched_fast import D3_CENTER, D6_CENTER
from pack_results import read

BASE = Path(__file__).resolve().parent


def score_subset(folder, select):
    t = [r for r in rows(folder / "downstream.csv") if r["block"] in select]
    assert len(t) == 128
    if (folder / "repeat.csv").is_file():
        u = [r for r in rows(folder / "repeat.csv") if r["block"] in select]
        return repeated(t, u)["overall"]
    return {k: score(t, k) for k in ("c8", "bf16")}


def compact(folder, select):
    docs = rows(folder / "downstream.csv")
    members = {r["item"] for r in docs if r["block"] in select}
    assert len(members) == 128
    rows_per = {}
    stages = {c: [] for c in CTX}
    reserve = []
    incidence = Counter()
    for v in rows(folder / "downstream_layers.csv.gz"):
        i = v["item"]
        c = int(v["context"])
        key = (i, c, int(v["rank"]), int(v["layer"]))
        assert key not in rows_per
        err = float(v["l2"])
        rows_per[key] = err
        stages[c].append(err)
        if i in members:
            reserve.append(v)
        if err >= 0.008:
            incidence[key[3]] += 1
    assert len(reserve) == 128 * 288 and len(rows_per) == 387 * 288
    tails = {}
    for c, values in stages.items():
        values.sort()
        tails[c] = {
            "n": len(values),
            "p99_by_tensor": values[(99 * len(values) + 99) // 100 - 1],
            "max": values[-1],
            "ge_0.8pct": sum(x >= 0.008 for x in values),
            "ge_1pct": sum(x >= 0.01 for x in values),
        }
    return rows_per, {
        "reserve": relative(reserve),
        "reserve_score": score_subset(folder, select),
        "tails": tails,
        "layers_ge_0.8pct": dict(incidence.most_common()),
    }


def by_process(path):
    """Do not mistake a different engine's wall time for a change in PV."""
    data = rows(path)
    result = {}
    for block in sorted({d["block"] for d in data}):
        batch = [d for d in data if d["block"] == block]
        assert len(batch) == (3 if block == "block06.json" else 64)
        metrics = {"rows": len(batch)}
        for stage in ("prefill", "decode", "wall"):
            q = [float(d["c8_" + stage + "_ms"]) for d in batch]
            r = [float(d["pv8_" + stage + "_ms"]) for d in batch]
            saved = [x - y for x, y in zip(q, r)]
            metrics[stage] = {
                "c8_ms": median(q),
                "pv8_ms": median(r),
                "paired_median_saved_ms": median(saved),
                "wins": sum(z > 0 for z in saved),
            }
        result[block] = metrics
    return result


def compare(left, right):
    design = read(BASE / "diagnostics" / "plan.json")
    select = set(design["last_two_blocks"])
    assert select == {"block04.json", "block05.json"}
    m3, m6 = (read(d / "run.json") for d in (left, right))
    for field in (
        "board",
        "dies",
        "model",
        "vllm",
        "graph",
        "warmups",
        "outer",
        "inner_query",
        "output_tokens",
        "tp",
        "swiglu",
        "input_sha256",
        "checkpoint_index_sha256",
        "trajectory_sha256",
        "bf16",
        "benchmark",
    ):
        assert m3[field] == m6[field], field
    # D3 places the long-context mask at 12 MiB. D6 needs 24 MiB for six slots.
    assert m3["center_sha256"] == D3_CENTER
    assert m6["center_sha256"] == D6_CENTER
    for field in ("c8_f16", "c8_s8"):
        assert m3["binaries"][field] == m6["binaries"][field]
    for k in (3, 6):
        m = m3 if k == 3 else m6
        captured = read(BASE / "diagnostics" / "incident" / "source.json")
        assert captured["sources"]["d" + str(k)]["candidate"] == m["binaries"]["pv8_32"]
    assert ("bf16_repeat" in m3) == ("bf16_repeat" in m6)
    if "bf16_repeat" in m3:
        assert m3["bf16_repeat"] == m6["bf16_repeat"]
    out = {}
    for label, folder in (("three", left), ("six", right)):
        check = audit(folder)
        records, section = compact(folder, select)
        section["paired_prefill_saved_ms"] = check["full"]["prefill_ms"][
            "paired_median_ms"
        ]
        section["paired_wall_saved_ms"] = check["full"]["wall_ms"]["paired_median_ms"]
        section["per_process"] = {
            table: by_process(folder / table)
            for table in ("downstream.csv", "repeat.csv")
            if (folder / table).is_file()
        }
        out[label] = section
        if label == "three":
            prev = records
        else:
            assert prev.keys() == records.keys()
            out["difference"] = {}
            for c in CTX:
                d = [prev[k] - v for k, v in records.items() if k[1] == c]
                out["difference"][c] = {
                    "count": len(d),
                    "lower_for_six": sum(v > 0 for v in d),
                    "median_drop": median(d),
                }
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    print(
        json.dumps(
            compare(BASE / "evidence_3", BASE / "evidence"),
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
        )
    )
