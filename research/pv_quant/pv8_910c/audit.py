"""Audit the published tables offline with the Python standard library."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from math import comb, isclose, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import median

from summarize import F16, S8, pair

CTX = (16384, 24576, 32768)
CASES = {(r, l, c) for r in range(2) for l in range(48) for c in CTX}


def rows(p):
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index(row):
    return int(row["rank"]), int(row["layer"]), int(row["context"])


def relative(items, prefix=""):
    e, n = 0.0, 0.0
    values = []
    for row in items:
        a = float(row[prefix + "sq_error"])
        b = float(row[prefix + "sq_norm"])
        v = float(row[prefix + "l2"])
        assert isfinite(a) and isfinite(b) and a >= 0 and b > 0
        assert isclose(v, sqrt(a / b), rel_tol=2e-6, abs_tol=1e-10), (v, a, b)
        values.append(v)
        e += a
        n += b
    return {
        "count": len(values),
        "global_l2": sqrt(e / n),
        "worst": max(values),
        "below": sum(v < 0.01 for v in values),
        "median": median(values),
    }


def paired_interval(x, y):
    # Sampling unit is an A/B pair, never a graph replay inside the pair.
    rng = Random(910)
    assert len(x) == len(y)
    z = [i - j for i, j in zip(x, y)]
    samples = sorted(median(rng.choices(z, k=len(z))) for _ in range(5000))
    return [samples[125], samples[4874]]


def score(items, base="c8"):
    correct = Counter((int(t[base]), int(t["pv8"])) for t in items)
    n = len(items)
    wins = correct[(0, 1)]
    losses = correct[(1, 0)]
    changed = wins + losses
    rng = Random(910)
    delta = [int(t["pv8"]) - int(t[base]) for t in items]
    samples = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(5000))
    # Exact McNemar test, for descriptive use only. Neither it nor an
    # interval crossing zero is a proof of equivalence.
    p = min(
        1.0,
        2 * sum(comb(changed, j) for j in range(min(wins, losses) + 1)) / (2**changed),
    )
    return {
        "n": n,
        "control": base,
        "baseline": correct[(1, 1)] + losses,
        "pv8": correct[(1, 1)] + wins,
        "wins": wins,
        "losses": losses,
        "same_choice": sum(
            int(t["same_choice" if base == "c8" else "same_choice_bf16"]) for t in items
        ),
        "missing": [
            sum(int(t[k + "_no_choice"]) for t in items) for k in (base, "pv8")
        ],
        "delta": (wins - losses) / n,
        "bootstrap95": [samples[125], samples[4874]],
        "mcnemar_p": p,
    }


def check_model(d, info):
    t = rows(d / "model.csv")
    groups = defaultdict(dict)
    for row in t:
        i = int(row["sample"])
        j = int(row["position"])
        key = row["mode"]
        assert j in (0, 1) and key == ("int8" if (i + j) % 2 else "frozen")
        for r in ("0", "1"):
            assert int(row["hits" + r]) == (144 if key == "int8" else 0)
            assert int(row["replays" + r]) == 127
        assert key not in groups[i]
        groups[i][key] = row
    assert sorted(groups) == list(range(16)) and len(t) == 32 and info["warmups"] == 2
    report = {}
    for col in ("prefill_ms", "decode_ms", "wall_ms"):
        x, y = (
            [float(g[name][col]) for g in groups.values()]
            for name in ("frozen", "int8")
        )
        report[col] = {**pair(x, y), "paired_median_95_ms": paired_interval(x, y)}
    return report


def check_device(d, info):
    table = rows(d / "graph.csv")
    out = {}
    assert len(info["op"]) == 4
    assert len(table) == 60 * 8
    for ctx in (16384, 32768):
        for rank in range(2):
            (meta,) = [
                i for i in info["op"] if i["context"] == ctx and i["rank"] == rank
            ]
            assert meta["l2_c8"] < 0.01 and meta["l2_oracle"] < 0.01
            assert (
                meta["guard_rejections"][0] == 0
                and min(meta["guard_rejections"][1:]) > 0
            )
            for kind in ("update", "ready"):
                q = [
                    z
                    for z in table
                    if int(z["rank"]) == rank
                    and int(z["context"]) == ctx
                    and z["boundary"] == kind
                ]
                assert [int(z["sample"]) for z in q] == list(range(60))
                for name in ("c8", "cann") if ctx == 32768 else ("c8",):
                    base = [float(z[name + "_ms"]) for z in q]
                    test = [float(z["pv8_ms"]) for z in q]
                    out[f"{ctx}/{rank}/{kind}/{name}"] = pair(base, test)
    future = rows(d / "causal.csv")
    assert len(future) == 17 * 4
    for ctx in (16384, 32768):
        for rank in range(2):
            cases = [
                v for v in future if int(v["context"]) == ctx and int(v["rank"]) == rank
            ]
            assert len({int(t["cut"]) for t in cases}) == 17
            assert (
                sum(
                    int(v["changed_scales"]) > 0 and int(v["cut"]) % 512 != 0
                    for v in cases
                )
                >= 10
            )
            for v in cases:
                assert int(v["visible_changes"]) == 0 < int(v["later_changes"])
                assert int(v["cut"]) * 2048 == int(v["checked"])
    return out


def check_layers(d, prefix=""):
    a = rows(d / (prefix + "layers.csv"))
    assert len(a) == len(CASES) and set(map(index, a)) == CASES
    for v in a:
        assert (
            float(v["live_l2"]) < 0.01
            and abs(float(v["live_l2"]) - float(v["vs_c8_l2"])) < 1e-6
        )
        assert int(v["heads"]) == 16 and int(v["rows"]) == 8192 and int(v["flags"]) == 0
        assert int(v["panel_repeats"]) > 0
    by_ctx = {}
    for ctx in CTX:
        items = [v for v in a if int(v["context"]) == ctx]
        t = {
            k: relative(items, k + "_")
            for k in (
                "contract",
                "vs_c8",
                "fixed",
                "archive_full",
                "full",
                "qk_only",
                "vs_ideal_mixed",
            )
        }
        assert max(t[v]["worst"] for v in ("contract", "vs_c8")) < 0.01
        t["isolated"] = pair(
            [float(x["panel_c8_ms"]) for x in items],
            [float(x["panel_pv8_ms"]) for x in items],
        )
        t["row_p99_max"] = max(float(z["p99"]) for z in items)
        t["row_max"] = max(float(z["max_row"]) for z in items)
        t["head_max"] = max(float(z["max_head"]) for z in items)
        t["rejects"] = sum(int(v["fallback_rows"]) for v in items)
        for col in ["first_mass", "recent_mass"]:
            t[col] = sum(float(v[col]) for v in items) / (96 * 8192 * 16 - t["rejects"])
        by_ctx[ctx] = t
    return by_ctx


def repeated(first, second):
    """Treat the question as the sampling unit. Both repetitions stay together."""
    assert len(first) == len(second)
    for old, new in zip(first, second):
        assert old["item"] == new["item"] and old["block"] == new["block"]
        assert old["index"] == new["index"] and old["domain"] == new["domain"]
        assert {old["first"], new["first"]} == {"frozen", "int8"}
        assert int(old["audited"]) == 1 and int(new["audited"]) == 0
        for name in ("bf16", "c8", "pv8"):
            assert int(new[name]) in (0, 1)
            assert not (int(new[name]) and int(new[name + "_no_choice"]))
            assert 0 <= int(new[name + "_n"]) <= 128
            for phase in ("prefill", "decode", "wall"):
                x = float(new[name + "_" + phase + "_ms"])
                assert x > 0 and isfinite(x)

    def compare(pairs, base):
        n = len(pairs)
        baseline = [(int(a[base]) + int(b[base])) / 2 for a, b in pairs]
        updated = [(int(a["pv8"]) + int(b["pv8"])) / 2 for a, b in pairs]
        diff = [u - v for u, v in zip(updated, baseline)]
        rng = Random(910)
        samples = sorted(sum(rng.choices(diff, k=n)) / n for _ in range(5000))
        return {
            "n": n,
            "base": base,
            "control_rate": sum(baseline) / n,
            "candidate_rate": sum(updated) / n,
            "delta": sum(diff) / n,
            "bootstrap95": [samples[125], samples[4874]],
            "repeat_flips": {
                name: sum(int(a[name]) != int(b[name]) for a, b in pairs)
                for name in ("bf16", "c8", "pv8")
            },
            "both_better": sum(t == 1 for t in diff),
            "both_worse": sum(t == -1 for t in diff),
        }

    out = {}
    for label, items in (
        ("overall", list(zip(first, second))),
        (
            "holdout",
            [(a, b) for a, b in zip(first, second) if a["block"] != "block06.json"],
        ),
    ):
        out[label] = {base: compare(items, base) for base in ("c8", "bf16")}
        out[label]["second"] = {
            base: score([x[1] for x in items], base) for base in ("c8", "bf16")
        }
    times = {}
    for phase in ("prefill", "decode", "wall"):
        xx = [float(k["c8_" + phase + "_ms"]) for k in second]
        yy = [float(k["pv8_" + phase + "_ms"]) for k in second]
        times[phase] = {
            **pair(xx, yy),
            "paired_median_95_ms": paired_interval(xx, yy),
            "bf16_ms": median(float(k["bf16_" + phase + "_ms"]) for k in second),
        }
    out["time_ms"] = times
    return out


def audit_proofs(studies):
    """Every mask difference must have an independent C8 union replay.

    The verdicts may differ at a floating point threshold. Keep the original
    unmodified outputs in the norms and record the exact tiles involved.
    """
    diffs = []
    for z in studies:
        count = int(z["flags"])
        if not count:
            assert not z.get("guard_proof")
            continue
        proof = json.loads(z["guard_proof"])
        assert proof["method"] == "forced_union_v1" and proof["both_match"] is True
        old, new, halves = [set(proof[t]) for t in ("old_only", "new_only", "halves")]
        assert count == len(halves) == len(proof["halves"])
        assert all(isinstance(k, int) and 0 <= k < 2048 for k in halves)
        assert old.isdisjoint(new) and old | new <= {k // 2 for k in halves}
        assert len(old) == len(proof["old_only"]) and len(new) == len(proof["new_only"])
        common = proof["common"]
        assert isinstance(common, int) and common >= 0
        assert (
            common + len(new) == int(z["rejects"]) and common + len(old | new) <= 1024
        )
        e, n = proof["sq_error"], proof["sq_norm"]
        assert (
            0 <= e <= float(z["sq_error"]) * 1.00001
            and 0 <= n <= float(z["sq_norm"]) * 1.00001
        )
        assert (old or new) or (not e and not n)
        diffs.append(
            {**{k: z[k] for k in ("item", "layer", "context", "rank", "l2")}, **proof}
        )
    return diffs


def check_tasks(d, info):
    from prepare_longbench import DATA, TEMPLATE, VERSION

    manifest = info["benchmark"]
    assert (
        manifest["version"] == VERSION
        and manifest["data_sha256"] == DATA
        and manifest["template_sha256"] == TEMPLATE
    )
    assert len(info["bf16"]["samples_ms"]) == 16 and all(
        len(t) == 3 for t in info["bf16"]["samples_ms"]
    )
    assert info["bf16"]["trajectory_sha256"] == info["trajectory_sha256"]
    t = rows(d / "downstream.csv")
    studies = rows(d / "downstream_layers.csv.gz")
    assert manifest["total"] == 503 and len(t) == manifest["eligible"] == 387
    seq = [v["item"] for v in t]
    assert sorted(set(seq)) == seq
    blocks = manifest["batches"]
    assert [v["block"] for v in t] == [
        b["file"] for b in blocks for _ in range(b["count"])
    ]
    expected = {}
    for row in t:
        n = int(row["index"])
        assert int(row["origin_tokens"]) >= 32768
        assert row["first"] == ("int8" if (n + n // 4) % 2 else "frozen")
        for k in ("pv8", "c8", "bf16"):
            assert 0 <= int(row[k + "_n"]) <= 128
            assert int(row[k]) in (0, 1) and int(row[k + "_no_choice"]) in (0, 1)
            assert not (int(row[k + "_no_choice"]) and int(row[k]))
        if int(row["same_choice"]):
            assert row["c8"] == row["pv8"]
        if int(row["same_choice_bf16"]):
            assert row["bf16"] == row["pv8"]
        assert int(row["audited"]) == 1
        expected[row["item"]] = row["item"]
    by_request = defaultdict(list)
    for item in studies:
        by_request[item["item"]].append(item)
    assert set(by_request) == set(expected.values())
    for item in by_request.values():
        assert len(item) == len(CASES) and set(map(index, item)) == CASES
    # The three-case smoke block also screened an earlier version. Report
    # separate estimates on the six blocks never used for that pilot.
    holdout = [v for v in t if v["block"] != "block06.json"]
    assert len(holdout) == 384
    paired = {}
    for phase in ("prefill", "decode", "wall"):
        ts = {
            arm: [float(v[arm + "_" + phase + "_ms"]) for v in t]
            for arm in ("bf16", "c8", "pv8")
        }
        assert all(isfinite(v) and v > 0 for a in ts.values() for v in a)
        paired[phase] = {
            **pair(ts["c8"], ts["pv8"]),
            "paired_median_95_ms": paired_interval(ts["c8"], ts["pv8"]),
            "bf16_ms": median(ts["bf16"]),
        }

    notes = {}
    if "bf16_repeat" in info:
        assert info["bf16_repeat"]["trajectory_sha256"] == info["trajectory_sha256"]
        notes["repeat"] = repeated(t, rows(d / "repeat.csv"))
    if "pilot" in info:
        p = info["pilot"]
        assert p["long"] != info["binaries"]["pv8_32"]
        pilot_ids = [v["item"] for v in t if v["block"] == "block06.json"]
        assert [v["item"] for v in p["records"]] == pilot_ids
        detail = []
        for record in p["records"]:
            old = record["candidate_errors"]
            assert len(old) == len(CASES) and {tuple(z[:3]) for z in old} == CASES
            new = by_request[record["item"]]
            detail.append(
                {
                    "old_worst": max(v[3] for v in old),
                    "current_worst": max(float(v["l2"]) for v in new),
                    "old_over": sum(v[3] >= 0.01 for v in old),
                    "current_over": sum(float(v["l2"]) >= 0.01 for v in new),
                    "rejects": [
                        sum(v[4] for v in old),
                        sum(int(v["rejects"]) for v in new),
                    ],
                }
            )
        notes["pilot"] = detail

    def request_summary(k):
        items = by_request[k]
        return {
            "item": k,
            "l2": relative(items)["global_l2"],
            "passes": sum(float(v["l2"]) < 0.01 for v in items),
        }

    request_results = [request_summary(z) for z in by_request]
    worst = max(studies, key=lambda z: float(z["l2"]))
    row_q99 = [float(z["p99"]) for z in studies]
    assert all(isfinite(v) and v >= 0 for v in row_q99)
    assert all(0 <= int(z["rejects"]) <= 1024 for z in studies)
    verified_guards = audit_proofs(studies)
    assert all(float(z["l2"]) >= 0 for z in studies)
    domains = sorted({v["domain"] for v in t})
    return {
        **notes,
        "overall": score(t),
        "holdout": score(holdout),
        "holdout_original": score(holdout, "bf16"),
        "time_ms": paired,
        "against_original": score(t, "bf16"),
        "domain": {z: score([v for v in t if v["domain"] == z]) for z in domains},
        "sampled": len(expected),
        "per_request": {
            "max": max(x["l2"] for x in request_results),
            "median": median(x["l2"] for x in request_results),
            "passed": sum(x["l2"] < 0.01 for x in request_results),
            "all_layers_pass": sum(x["passes"] == len(CASES) for x in request_results),
        },
        "row_p99": {
            "count": len(row_q99),
            "median": median(row_q99),
            "worst": max(row_q99),
            "below": sum(q < 0.01 for q in row_q99),
        },
        "total_tiles": len(studies) * 1024,
        "worst_case": {k: worst[k] for k in ("item", "rank", "layer", "context", "l2")},
        "audit": relative(studies),
        "rejections": sum(int(row["rejects"]) for row in studies),
        "guard_proofs": verified_guards,
        "flag_changes": sum(int(row["flags"]) for row in studies),
        "per_context": {
            c: relative([v for v in studies if int(v["context"]) == c]) for c in CTX
        },
    }


def check_ablation(d, prefix=""):
    ab = rows(d / (prefix + "ablation.csv"))
    assert len(ab) == 96 and set(map(index, ab)) == {
        key for key in CASES if key[2] == 32768
    }
    assert all(int(t["queries"]) == 192 for t in ab)
    ab_stats = {
        k: relative(ab, k + "_")
        for k in (
            "page",
            "first",
            "recent",
            "first_recent",
            "ideal",
            "one_anchor_v",
            "two_anchor_v",
            "one_v_only",
            "two_v_only",
            "no_anchors",
            "no_digits",
            "center",
            "all",
            "real_pv8",
            "contract",
        )
    }
    assert ab_stats["contract"]["worst"] < 0.01
    return ab_stats


def audit(d):
    if not __debug__:
        raise RuntimeError("Evidence checks require Python assertions")
    info = json.loads((d / "run.json").read_text(encoding="utf-8"))
    extra_tables = (
        {"articles.layers.csv", "articles.ablation.csv"}
        if "articles" in info
        else set()
    )
    if "bf16_repeat" in info:
        extra_tables.add("repeat.csv")
    assert set(info["tables"]) == extra_tables | {
        "ablation.csv",
        "graph.csv",
        "causal.csv",
        "model.csv",
        "layers.csv",
        "downstream.csv",
        "downstream_layers.csv.gz",
    }
    for table, value in info["tables"].items():
        # Git may use CRLF in a Windows checkout.
        assert (
            hashlib.sha256(
                (d / table).read_bytes()
                if table.endswith(".gz")
                else (d / table).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            == value
        ), table
    assert info["binaries"]["c8_s8"] == S8 and info["binaries"]["c8_f16"] == F16
    assert info["link"]["mid_binary"] == info["binaries"]["pv8_16"]
    assert info["link"]["long_binary"] == info["binaries"]["pv8_32"]
    assert (
        not info["link"]["mismatches"]
        and info["link"]["elements_per_arm"] == 288 * 8192 * 16 * 128
    )
    assert (
        info["dies"] == [info["board"] * 2, info["board"] * 2 + 1] and info["tp"] == 2
    )
    assert info["graph"] == "FULL_DECODE_ONLY" and info["host"] == "arg_cache"
    assert info["swiglu"] == "pipe8" and info["output_tokens"] == 128
    assert info["outer"] == 32768 and info["inner_query"] == 8192
    if "articles" in info:
        meta = info["articles"]
        assert meta["board"] == info["board"]
        assert meta["center_sha256"] == info["center_sha256"]
        assert (
            meta["input_sha256"] == meta["link"]["input_sha256"] != info["input_sha256"]
        )
        assert not meta["link"]["mismatches"]
        assert meta["link"]["elements_per_arm"] == 288 * 8192 * 16 * 128
        for k in ("mid_binary", "long_binary"):
            assert meta["link"][k] == info["link"][k]
    return {
        "ablation": check_ablation(d),
        **(
            {
                "articles": {
                    "layers": check_layers(d, "articles."),
                    "ablation": check_ablation(d, "articles."),
                }
            }
            if "articles" in info
            else {}
        ),
        "op": check_device(d, info),
        "full": check_model(d, info),
        "layers": check_layers(d),
        "bf16_ms": [median(v) for v in zip(*info["bf16"]["samples_ms"])],
        "tasks": check_tasks(d, info),
        "natural": info["natural"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evidence",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "evidence",
    )
    print(json.dumps(audit(parser.parse_args().evidence), indent=2, allow_nan=False))
