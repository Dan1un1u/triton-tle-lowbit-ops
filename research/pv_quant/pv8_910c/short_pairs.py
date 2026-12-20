"""Cross-check both 32K short-answer trials and isolate normal C8 variability."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import short_audit as qa

ROOT = Path(__file__).resolve().parent / "diagnostics"
SETS = ("short", "layerqa")
NAMES = ("bf16", "c8_six", "six", "c8_layer", "mixed")
STAGES = ("prefill", "decode", "request")
HEAD = (
    qa.POS
    + ["same_c8_runs", "same_pv_runs"]
    + [f"{n}_{k}" for n in NAMES for k in STAGES]
)


def read_csv(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def same_fields(left, right):
    for k in qa.POS + [k for k in qa.OUT if k.startswith("bf16_")]:
        assert left[k] == right[k]


def check_time(values):
    a, b, wall = values
    assert 0 < a < wall and 0 < b < wall and a + b <= wall + 0.1 and wall < 1e6


def from_tasks(f, z, w, plan):
    for j, (bf, s, l) in enumerate(
        zip(f["tasks"], z["tasks"], w["tasks"], strict=True)
    ):
        score = []
        for x in (s, l):
            summary, _ = qa.checked_row(j, x, bf, plan)
            score.append(dict(zip(qa.OUT, map(str, summary), strict=True)))
        same_fields(*score)
        times = []
        for a in (bf, s["frozen"], s["int8"], l["frozen"], l["int8"]):
            check_time(a["elapsed_ms"])
            times.extend(a["elapsed_ms"])
        equal = [
            int(s[k]["answer_sha"] == l[k]["answer_sha"]) for k in ("frozen", "int8")
        ]
        yield score, [score[0][k] for k in qa.POS] + equal + times


def source(root):
    selected = []
    protocols = []
    for name in SETS:
        path = root / name
        selected.append(read_csv(path / "score.csv"))
        protocols.append(qa.pack.read(path / "protocol.json"))
    from mixed_depth import plan

    assert protocols[0]["policy"] is None and protocols[1]["policy"] == plan()
    for k in ("bench", "adapter", "control", "kernels", "board"):
        assert protocols[0][k] == protocols[1][k]
    assert len(selected[0]) == len(selected[1]) == 1024
    assert len({v["item"] for v in selected[0]}) == 1024
    for x, y in zip(*selected, strict=True):
        same_fields(x, y)
    for x, y in zip(*(v["sources"] for v in protocols), strict=True):
        assert x["bf"] == y["bf"]
    return selected, protocols


def build(a):
    saved, proof = source(a.root)
    lines = []
    for i, (fp, p6, pm) in enumerate(zip(a.bf, a.six, a.mixed, strict=True)):
        f, s, m = map(qa.pack.read, (fp, p6, pm))
        for d, file in zip(proof, (p6, pm), strict=True):
            assert d["sources"][i] == {"bf": qa.digest(fp), "w8": qa.digest(file)}
        block = qa.data_plan(proof[0]["bench"])[i]
        for j, (scores, times) in enumerate(from_tasks(f, s, m, block)):
            assert [record[64 * i + j] for record in saved] == scores
            lines.append(times)
    assert len(lines) == 1024
    with (a.root / "layerqa" / "paired.csv").open(
        "x", encoding="utf8", newline=""
    ) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEAD)
        writer.writerows(lines)


def timed(lines, first, second, phase):
    x = [float(a[f"{first}_{phase}"]) for a in lines]
    y = [float(a[f"{second}_{phase}"]) for a in lines]
    gaps = [w - v for w, v in zip(x, y, strict=True)]
    m = [median(gaps[j : j + 64]) for j in range(0, len(gaps), 64)]
    return {
        "baseline": median(x),
        "candidate": median(y),
        "ratio": median(x) / median(y),
        "wins": sum(v > 0 for v in gaps),
        "paired_ms": median(gaps),
        "block_range": [min(m), max(m)],
    }


def inspect(root=ROOT):
    (ds, ms), _ = source(root)
    rows = read_csv(root / "layerqa" / "paired.csv")
    assert len(rows) == 1024 and list(rows[0]) == HEAD
    for a, b, r in zip(ds, ms, rows, strict=True):
        for k in qa.POS:
            assert r[k] == a[k]
        for key, flag in (("c8", "same_c8_runs"), ("pv", "same_pv_runs")):
            assert r[flag] in ("0", "1")
            if r[flag] == "1":
                assert (
                    a[key + "_em"] == b[key + "_em"]
                    and a[key + "_f1"] == b[key + "_f1"]
                )
                if key == "pv":
                    assert a["same_bf16"] == b["same_bf16"]
        for n in NAMES:
            check_time([float(r[n + "_" + k]) for k in STAGES])
    out = {}
    for domain in ("all", "squad", "hotpot"):
        triples = [
            t
            for t in zip(rows, ds, ms, strict=True)
            if domain in ("all", t[0]["domain"])
        ]
        lines = [t[0] for t in triples]
        assert len(lines) == (1024 if domain == "all" else 512)
        item = out[domain] = {"n": len(lines)}
        # Only the two model branches in the same process are timed as pairs.
        for key, u, v in (("six", "c8_six", "six"), ("mixed", "c8_layer", "mixed")):
            item[key] = {k: timed(lines, u, v, k) for k in STAGES}
        item["same_control_answers"] = sum(int(t["same_c8_runs"]) for t in lines)
        item["same_candidate_answers"] = sum(int(t["same_pv_runs"]) for t in lines)
        item["control_flips"] = sum(a["c8_em"] != b["c8_em"] for _, a, b in triples)
        item["candidate_flips"] = sum(a["pv_em"] != b["pv_em"] for _, a, b in triples)
        for primary, secondary in (("six", 1), ("mixed", 2)):
            item[primary]["switches"] = sum(
                t[secondary]["c8_em"] != t[secondary]["pv_em"] for t in triples
            )
            item[primary]["same_answers"] = sum(
                int(t[secondary]["same_c8"]) for t in triples
            )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    for key in ("bf", "six", "mixed"):
        p.add_argument("--" + key, type=Path, nargs=16)
    args = p.parse_args()
    if any((args.bf, args.six, args.mixed)):
        assert all((args.bf, args.six, args.mixed))
        build(args)
    print(json.dumps(inspect(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
