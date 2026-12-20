"""Separate sensitivity check of the 216 structured recall questions.

This check was chosen after the first 54. Neither previous samples nor
outliers are discarded. Reversing the order means redoing free generation,
not changing the 32K prompt, the expected answer or any runtime path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import record_audit as source
from mixed_depth import plan
from pack_results import read
from short_audit import selected

BASE = Path(__file__).resolve().parent
ROOT = BASE / "diagnostics" / "records"
ARMS = ("frozen", "int8")
NAMES = ("c8", "pv")


def observe(row):
    exact, mask, found = source.score(row, True)
    return [exact, mask, found, row["numbers"], row["response_tokens"]]


def batch(i, first, second, ledger):
    assert 2 <= i <= 5
    batch_info = ledger["batches"][i]
    meta = read(BASE / "evidence" / "run.json")
    for run in (first, second):
        selected(run, batch_info, meta, source.DIGEST, plan())
    assert first["pv"] == second["pv"]
    for idx, (a, b) in enumerate(zip(first["tasks"], second["tasks"], strict=True)):
        expected = ledger["rows"][sum(source.inputs.COUNTS[:i]) + idx]
        assert a["input_sha"] == b["input_sha"] == expected["request_sha256"]
        assert a["id"] == b["id"] == expected["id"]
        assert a["kind"] == b["kind"] == expected["domain"]
        assert a["index"] == b["index"] == idx and a["tokens"] == b["tokens"] == 32768
        assert b["repeat_reversed"] and "audit" not in b
        assert len(a["audit"]) == 288 and "repeat_reversed" not in a
        assert a["order"] == list(ARMS)[:: 1 - 2 * ((idx // 4 + idx) % 2)]
        assert a["order"] == b["order"][::-1]
        for row in (a, b):
            assert row["suite"] == 0
            assert row["frozen"]["hits"] == [0, 0] and row["int8"]["hits"] == [144, 144]
        yield {
            "item": a["id"],
            "domain": a["kind"],
            "scores": [[observe(row[k]) for k in ARMS] for row in (a, b)],
            "unchanged": [a[k]["answer_sha"] == b[k]["answer_sha"] for k in ARMS],
        }


def build(folder, original, repeat):
    manifest = source.plan(folder / "manifest.json")
    summary = read(folder / "study.json")
    assert summary["policy"] == "mixed"
    out = {"items": [], "source": []}
    for i, (one, two) in enumerate(zip(original, repeat, strict=True), 2):
        digests = [source.inputs.digest(n) for n in (one, two)]
        assert digests[0] == summary["runs"][i][0] and digests[0] != digests[1]
        out["source"].append(digests)
        out["items"].extend(batch(i, read(one), read(two), manifest))
    verify(out, folder)
    with (folder / "reverse.json").open("x", encoding="ascii", newline="\n") as f:
        json.dump(out, f, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
        f.write("\n")


def analyze(rows):
    # One observation consists of two pairs of generations and all eight
    # answers per question. Resample entire observations, not individual fields.
    key = ("exact", "ordered", "retrieved", "no_six_digit", "exactly_eight_numbers")
    features = np.asarray(
        [
            [
                [
                    [int(exact), sum(mask) / 8, recovered / 8, int(n == 0), int(n == 8)]
                    for exact, mask, recovered, n, _ in trial
                ]
                for trial in row["scores"]
            ]
            for row in rows
        ]
    )
    assert features.shape == (len(rows), 2, 2, len(key))
    d = (features[:, :, 1] - features[:, :, 0]).mean(axis=1)
    n = len(rows)
    draws = np.random.default_rng(32591).multinomial(n, [1 / n] * n, size=10000)
    ci = np.quantile((draws @ d) / n, [0.025, 0.975], axis=0)
    result = {
        "size": n,
        "same_answer": [sum(row["unchanged"][i] for row in rows) for i in (0, 1)],
    }
    for i, k in enumerate(key):
        m = features[:, :, :, i]
        result[k] = {
            "counts": np.rint(m.sum(axis=0) * (8 if i in (1, 2) else 1)).astype(int).tolist(),
            "mean": m.mean(axis=(0, 1)).tolist(),
            "delta": float(d[:, i].mean()),
            "95": ci[:, i].tolist(),
            "repeat_changed": (m[:, 0] != m[:, 1]).sum(axis=0).tolist(),
        }
    return result


def verify(doc, folder=ROOT):
    summary = read(folder / "study.json")
    rows = doc["items"]
    assert len(rows) == 216 and len(doc["source"]) == 4
    for i, (a, b) in enumerate(doc["source"], 2):
        assert a == summary["runs"][i][0] and a != b and len(b) == 64
    for row, ref in zip(rows, summary["scores"][96:], strict=True):
        assert row["item"] == ref["item"] and row["domain"] == ref["domain"]
        assert len(row["scores"]) == len(row["unchanged"]) == 2
        assert all(type(s) is bool for s in row["unchanged"])
        for j, key in enumerate(NAMES):
            assert row["scores"][0][j][:3] == ref[key]
            if row["unchanged"][j]:
                assert row["scores"][0][j] == row["scores"][1][j]
        for trial in row["scores"]:
            assert len(trial) == 2
            for exact, mask, recovered, n, tokens in trial:
                assert type(exact) is bool
                assert 0 <= tokens <= 128 and 0 <= sum(mask) <= recovered <= min(n, 8)
                assert len(mask) == 8 and set(mask) <= {0, 1}
                assert exact == (sum(mask) == 8 and n == 8)
    return {
        k: analyze([x for x in rows if k == "all" or x["domain"] == k])
        for k in ("all", "english", "chinese", "xml")
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--primary", type=Path, nargs=4)
    p.add_argument("--repeat", type=Path, nargs=4)
    a = p.parse_args()
    if a.primary or a.repeat:
        assert a.primary and a.repeat
        build(a.folder, a.primary, a.repeat)
    print(json.dumps(verify(read(a.folder / "reverse.json"), a.folder), allow_nan=False, indent=2))
