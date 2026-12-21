"""Break strict retrieval scores down by whether six-digit strings exist.

One resampling unit is always one prompt. Repeated runs are aggregated
within each prompt before drawing any bootstrap sample. No substitutions
for the primary parse and no dropping difficult prompts.
"""

import random
import re
from statistics import fmean

import audit
import recall
import vector_pair


def kind(case, row):
    digits = row["digit_runs"]
    assert all(re.fullmatch(r"\d+", v) for v in digits)
    six = [v for v in digits if re.fullmatch(r"[0-9]{6}", v)]
    assert six == row["predicted"]
    if six:
        return "parsed"
    assert row["table_seed"] in (recall.PRIMARY, recall.RESERVE)
    pool = random.Random(row["table_seed"] + case).sample(range(100000, 1000000), 3000)
    keys = [f"{pool.index(int(v)):04d}" for v in row["gold"]]
    if digits == keys:
        return "keys"
    if len(digits) == 8 and all(len(v) == 4 for v in digits):
        return "other_four"
    if not digits:
        return "no_digit"
    return "other"


def breakdown(doc, left, right):
    from collections import Counter

    rows = doc["retrieval"]
    assert len(rows) == 216
    sides = [left, right]
    modes = {k: Counter() for k in sides}
    steps = {}
    for i, r in enumerate(rows):
        assert r["case"] == i
        for k in sides:
            if "digit_runs" in r[k]:
                modes[k][kind(i, r[k])] += 1
        a, b = (r[k] for k in sides)
        t = f"{int(bool(a['predicted']))}{int(bool(b['predicted']))}"
        x = steps.setdefault(
            t, {"count": 0, "left": 0, "right": 0, "disagreements": []}
        )
        x["count"] += 1
        x["left"] += a["correct"]
        x["right"] += b["correct"]
        if t in ("10", "01"):
            x["disagreements"].append(i)
    assert sum(k["count"] for k in steps.values()) == 216
    assert all(sum(m.values()) in (0, 216) for m in modes.values())
    return {
        "left": left,
        "right": right,
        "parsed": steps,
        "numbers": {k: dict(v) for k, v in modes.items()},
    }


def paired_changes(left, right, a, b):
    """Measure run-to-run changes on a fixed set of prompts, not extra samples."""
    assert len(left) == len(right) > 0
    out = {
        "requests": len(left),
        "different_tokens": 0,
        "different_parse": 0,
        "different_score": 0,
        "different_targets": 0,
        "net_targets": 0,
        "net_both_parsed": 0,
        "net_one_parsed": 0,
    }
    for i, (x, y) in enumerate(zip(left, right)):
        assert x["case"] == y["case"] == i
        assert x["input_token_sha256"] == y["input_token_sha256"]
        lrow, rrow = x[a], y[b]
        for key in ("table_seed", "gold", "positions"):
            assert lrow[key] == rrow[key]
        for row in (lrow, rrow):
            assert len(row["ordered"]) == len(row["gold"]) == 8
            assert row["correct"] == sum(row["ordered"])
            assert row["predicted"] or not row["correct"]
        diff = lrow["output_token_sha256"] != rrow["output_token_sha256"]
        if not diff:
            assert lrow["predicted"] == rrow["predicted"]
            assert lrow["ordered"] == rrow["ordered"]
        reduced = bool(lrow["predicted"]) != bool(rrow["predicted"])
        delta = lrow["correct"] - rrow["correct"]
        out["different_tokens"] += diff
        out["different_parse"] += reduced
        out["different_score"] += delta != 0
        out["different_targets"] += sum(
            v != w for v, w in zip(lrow["ordered"], rrow["ordered"])
        )
        out["net_targets"] += delta
        out["net_one_parsed" if reduced else "net_both_parsed"] += delta
    return out


def changes(inputs, names):
    """Measure variation of unchanged controls and the paired substitution."""
    from itertools import combinations

    result = {"within": {}, "between_controls": {}}
    for name in names:
        rows = inputs[name]["retrieval"]
        candidate = "trial" if name.startswith("trial_") else "guard"
        result["within"][name] = paired_changes(rows, rows, candidate, "frozen")
    for earlier, later in combinations(names, 2):
        d, e = inputs[earlier], inputs[later]
        for field in (
            "config",
            "physical_board",
            "physical_devices",
            "host_modes",
            "prefill_swiglu_arms",
            "attention_binaries",
            "physical_attention_sha256",
            "qkv_binary_sha256",
            "prefill_down_binary",
            "page_size",
            "decode_graph_for_both_arms",
        ):
            assert d[field] == e[field]
        assert len(d["retrieval"]) == len(e["retrieval"]) == 216
        result["between_controls"][later + "_minus_" + earlier] = paired_changes(
            e["retrieval"], d["retrieval"], "frozen", "frozen"
        )
    return result


def repeats(inputs, result, names):
    assert len(names) == len(set(names)) > 0
    arms = list(vector_pair.ARMS)
    batch = [inputs[k] for k in names]
    assert all(d["pv"]["vector_trial"] == batch[0]["pv"]["vector_trial"] for d in batch)
    for k in names:
        assert result["scheduling"][k]["scores"]["n"] == 216
    assert all(len(d["retrieval"]) == 216 for d in batch)
    assert all(
        r[k]["table_seed"] == recall.PRIMARY
        for d in batch
        for r in d["retrieval"]
        for k in arms
    )
    # Independent invocations only. Do not count the guard arm again.
    scores = {k: [] for k in arms + ["bf16"]}
    exact = {k: [] for k in scores}
    bf = inputs["recall_bf"]["retrieval"]
    for i in range(216):
        r = [d["retrieval"][i] for d in batch]
        assert all(
            v["case"] == bf[i]["case"] == i
            and v["input_token_sha256"] == bf[i]["input_token_sha256"]
            for v in r
        )
        for k, current in scores.items():
            vs = [v[k] for v in r] if k != "bf16" else [bf[i][k]]
            current.append(100 * fmean(v["correct"] / 8 for v in vs))
            exact[k].append(100 * fmean(v["exact"] for v in vs))
    return {
        "runs": names,
        "accuracy_pct": {k: fmean(v) for k, v in scores.items()},
        "exact_pct": {k: fmean(v) for k, v in exact.items()},
        "paired_pp": {
            k: audit.paired(scores["trial"], scores[k], stat=fmean)
            for k in scores
            if k != "trial"
        },
        "paired_exact_pp": {
            k: audit.paired(exact["trial"], exact[k], stat=fmean)
            for k in exact
            if k != "trial"
        },
        "one_process": {k: breakdown(inputs[k], "trial", "frozen") for k in names},
    }


def reserve(inputs, result):
    """A disjoint sample. Keep it out of the primary repeat statistics."""
    ref = inputs["reserve_bf"]
    assert ref["completed"] and len(ref["retrieval"]) == recall.REQUESTS
    base = {r["input_token_sha256"] for r in inputs["recall_bf"]["retrieval"]}
    ids = {r["input_token_sha256"] for r in ref["retrieval"]}
    assert len(ids) == len(base) == recall.REQUESTS and not ids.intersection(base)
    assert [r["case"] for r in ref["retrieval"]] == list(range(recall.REQUESTS))
    for r in ref["retrieval"]:
        assert r["bf16"]["table_seed"] == recall.RESERVE
        kind(r["case"], r["bf16"])
    out = {"seed": recall.RESERVE, "new_prompts": len(ids)}
    for k in ("trial_reserve_recall", "trial_reserve_retrieval_documents"):
        if k not in inputs:
            continue
        assert inputs[k]["pv"]["reserve_table"]
        trial = result["scheduling"][k]["schedule"]
        assert trial == result["scheduling"]["trial_best_repeat"]["schedule"]
        if k.endswith("_documents"):
            out["outputs"] = result["scheduling"][k]["accuracy"]
            continue
        assert all(
            r[m]["table_seed"] == recall.RESERVE
            for r in inputs[k]["retrieval"]
            for m in vector_pair.ARMS
        )
        out["parse_counts"] = breakdown(inputs[k], "trial", "frozen")
    return out
