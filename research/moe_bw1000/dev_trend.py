"""Compare paired development answers with the cached native W8A8 control.

CPU only. Do not open independent panels or use this subset for acceptance.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import fmean

import quality_only as q


def keyed(rows):
    index = {(r["shard"], r["index"]): r for r in rows}
    assert len(index) == len(rows) == 16 and set(index) == {(0, i) for i in range(16)}
    assert Counter(r["domain"] for r in rows) == q.SMALL
    assert len({r["input_hash"] for r in rows}) == 16
    for row in rows:
        s = row["score"]
        assert isinstance(s["correct"], bool)
        assert 0 <= s["fields" if row["domain"] == "lookup" else "token_f1"] <= 1
    return index


def contrast(ref, data):
    """Count matched outcomes. Keep gains and losses separate, even when total scores tie."""
    assert set(ref) == set(data)
    assert all((r["input_hash"], r["domain"]) ==
               (data[k]["input_hash"], data[k]["domain"]) for k, r in ref.items())
    def correct(a):
        return a["score"]["correct"]

    def paired(rows):
        return dict(n=len(rows), hits=sum(correct(b) for a, b in rows),
                    gained=sum(not correct(a) and correct(b) for a, b in rows),
                    lost=sum(correct(a) and not correct(b) for a, b in rows),
                    output_changed=sum(a["output_hash"] != b["output_hash"] for a, b in rows))

    rows = [(r, data[k]) for k, r in ref.items()]
    result = paired(rows)
    result["domains"] = domains = {}
    for task in q.SMALL:
        sub = [(a, b) for a, b in rows if a["domain"] == task]
        metric = "fields" if task == "lookup" else "token_f1"
        domains[task] = dict(paired(sub), **{metric: fmean(b["score"][metric] for a, b in sub)})
    return result


def control(folder, name, paired=None):
    raw, _, image, source = q.collect(folder)
    assert raw["arm"] == name
    if paired:
        assert image == paired[2]
        for filename in ("pv_common.py", "pv_official.py"):
            assert source[filename] == paired[3][filename]
    return keyed(list(q.development(raw).values()))


def summarize(native, pair, bf16=None):
    import devpanel
    # Reject a formal candidate job before processing the model samples.
    plan = q.read(pair/"ffn-plan.json")
    assert not plan.get("panel") and plan["task"] == "natural" and plan["audit_dev"]
    assert not plan.get("standalone") and not plan.get("dev_crossover")
    runs, verified = devpanel.split(pair/"requests.json")
    assert plan == verified
    baseline, method = runs
    assert baseline == "s296" and method not in ("native", "bf16", baseline)
    paired = q.collect(pair)
    selected = {}
    for name, folder in (("native", native), ("bf16", bf16)):
        if folder is None:
            continue
        selected[name] = control(folder, name, paired)
    for name, model in runs.items():
        devpanel.review(model)
        assert not model.get("independent")
        selected[name] = keyed(model["samples"])
    return dict(split="development16", timing_eligible=False, independent=False, candidate=method,
                bf16_receipt=q.sha(bf16/"requests.json") if bf16 else None,
                reader=paired[3]["pv_common.py"], image=paired[2],
                source=plan["study"]["source"], pair_receipt=q.sha(pair/"requests.json"),
                control_receipt=q.sha(native/"requests.json"), denominator=16,
                compared_to_native={k: contrast(selected["native"], v) for k, v in selected.items()},
                compared_to_s296=contrast(selected["s296"], selected[method]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for development checks")
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--native", required=True, type=Path)
    p.add_argument("--pair", required=True, type=Path)
    p.add_argument("--bf16", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = summarize(a.native, a.pair, a.bf16)
    doc = json.dumps(result, indent=2, allow_nan=False)
    if a.out:
        with a.out.open("x") as target:
            target.write(doc + "\n")
    print(doc)
