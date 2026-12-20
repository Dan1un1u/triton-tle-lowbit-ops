"""Break strict retrieval scores down by whether six-digit strings exist.

One resampling unit is always one prompt. Repeated runs are aggregated
within each prompt before drawing any bootstrap sample. No substitutions
for the official parse and no dropping difficult prompts.
"""

import random
import re
from statistics import fmean

import audit
import vector_pair


def kind(case, row):
    digits = row["digit_runs"]
    assert all(re.fullmatch(r"\d+", v) for v in digits)
    six = [v for v in digits if re.fullmatch(r"[0-9]{6}", v)]
    assert six == row["predicted"]
    if six:
        return "parsed"
    pool = random.Random(81934062 + case).sample(range(100000, 1000000), 3000)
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


def repeats(inputs, result, names):
    assert len(names) == len(set(names)) > 0
    arms = list(vector_pair.ARMS)
    batch = [inputs[k] for k in names]
    assert all(d["pv"]["vector_trial"] == batch[0]["pv"]["vector_trial"] for d in batch)
    for k in names:
        assert result["scheduling"][k]["scores"]["n"] == 216
    assert all(len(d["retrieval"]) == 216 for d in batch)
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
