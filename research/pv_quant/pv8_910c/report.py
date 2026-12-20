"""Build a standalone local research report from audited, aggregate-only data."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import audit


def make(d):
    summary = audit.audit(d)
    details = json.loads((d / "run.json").read_text(encoding="utf-8"))
    rows = audit.rows(d / "downstream_layers.csv.gz")
    grouped = defaultdict(list)
    for row in rows:
        grouped[audit.index(row)].append(row)
    records = []
    for (r, l, c), group in sorted(grouped.items()):
        assert len(group) == 387
        q = sorted(float(x["l2"]) for x in group)
        rec = audit.relative(group)
        records.append(
            {
                "rank": r,
                "layer": l,
                "context": c,
                "median": median(q),
                "p95": q[367],
                "maximum": q[-1],
                "pooled": rec["global_l2"],
                "fail": 387 - rec["below"],
            }
        )
    samples = {}
    for source, prefix in (("archive", ""), ("articles", "articles.")):
        if prefix and "articles" not in summary:
            continue
        samples[source] = [
            dict(
                rank=r,
                layer=l,
                context=c,
                **{
                    k: float(row[k + "_l2"])
                    for k in ("vs_c8", "fixed", "contract", "archive_full", "full")
                },
                speed=float(row["panel_c8_ms"]) / float(row["panel_pv8_ms"]),
            )
            for row in audit.rows(d / (prefix + "layers.csv"))
            for (r, l, c) in [audit.index(row)]
        ]
    prof = next(
        x["profiles"] for x in details["op"] if x["rank"] == 0 and x["context"] == 32768
    )
    model = {
        s: [summary["full"][k + "_ms"] for k in ("prefill", "decode", "wall")]
        if s == "fixed"
        else [summary["tasks"]["time_ms"][k] for k in ("prefill", "decode", "wall")]
        for s in ("fixed", "tasks")
    }
    # The first BF16 free-generation pass overlapped the offline CPU checks.
    # Its per-task times are retained as diagnostics in downstream.csv. The
    # repeat was run without these workers, as were both fixed-trajectory sets.
    for i, phase in enumerate(("prefill", "decode", "wall")):
        model["tasks"][i] = dict(model["tasks"][i])
        rep = summary["tasks"].get("repeat")
        model["tasks"][i]["bf16_ms"] = rep["time_ms"][phase]["bf16_ms"] if rep else None
    for i, tm in enumerate(summary["bf16_ms"]):
        model["fixed"][i]["bf16_ms"] = tm
    matched = None
    # Only join the extra five-arm measurement to the archived study. A
    # separate replication with --data is never decorated with old timings.
    here = Path(__file__).resolve().parent
    if (
        d.resolve() == here / "evidence"
        and (here / "diagnostics/matched.json").is_file()
    ):
        from diagnostics import matched_fast

        old = here / "evidence_3/run.json"
        matched = matched_fast(
            json.loads((here / "diagnostics/matched.json").read_text(encoding="utf-8")),
            json.loads(old.read_text(encoding="utf-8")),
            details,
        )
    return {
        "matched": matched,
        "audit": summary,
        "model": model,
        "profile": prof,
        "records": records,
        "samples": samples,
        "board": details["board"],
        "dies": details["dies"],
        "version": details["vllm"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent / "evidence"
    )
    args = p.parse_args()
    data = json.dumps(
        make(args.data), separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    template = Path(__file__).with_name("report.tpl").read_text(encoding="utf-8")
    assert template.count("__REPORT__") == 1 and "</script" not in data.lower()
    args.out.write_text(template.replace("__REPORT__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
