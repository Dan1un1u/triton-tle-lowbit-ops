"""Controlled HotpotQA K/V crossover. Distinct questions, no pooling into main task."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import both_live as run
import key_audit
import key_live
import mixed_depth
import short_audit as qa
import value_live
from key_audit import digest, read, BASE, time_ok

OUT = BASE / "diagnostics" / "both_scale.json"
ARMS = run.LABELS


def validate_sources(doc):
    assert doc["joint_study"]
    attrs = doc["pv"]["joint_diagnostic"]
    assert attrs["source"] == digest(BASE / "both_live.py")
    assert attrs["template"] == digest(BASE / "key_live.py")
    assert attrs["input_hash"] == key_live.REQUEST
    assert attrs["scales"] == [key_live.SCALES, value_live.SCALES]
    hashes = {}
    assert set(doc["tables"]) == set(ARMS)
    for tag in ARMS:
        batch = doc["tables"][tag]
        assert len(batch) == 2
        for rank, rec in enumerate(batch):
            assert rec["rank"] == rank and rec["mode"] == tag and rec["layers"] == 48
            assert len(rec["delta"]) == 2
            assert all(0 < n <= 48 * 256 and 0 < d < 1e6 for n, d in rec["delta"])
            assert all(len(rec[k]) == 64 for k in ("k", "v"))
        hashes[tag] = [[r["k"], r["v"]] for r in batch]
    for a, b in zip(*(doc["tables"][tag] for tag in ARMS), strict=True):
        assert a["k"] != b["k"] and a["v"] != b["v"] and a["delta"] == b["delta"]
    return hashes


def select(candidate, bf16, manifest):
    spec = qa.data_plan(read(manifest))[run.BLOCK]
    d, ref = read(candidate), read(bf16)
    assert d["pv"]["benchmark"] == spec
    assert spec["file"] == f"block{run.BLOCK:02}.json" and spec["count"] == 64
    metadata = read(BASE / "evidence" / "run.json")
    qa.selected(d, spec, metadata, qa.adapter_digest(), mixed_depth.plan())
    qa.original(ref, spec, metadata)
    ids = validate_sources(d)
    rows = []
    for j, (case, baseline) in enumerate(zip(d["tasks"], ref["tasks"], strict=True)):
        row = key_audit.check_row(case, j, baseline, ids, kind="hotpot", labels=ARMS)
        row.pop("article")
        rows.append(row)
    return {
        "joint_study": True,
        "tables": d["tables"],
        "pv": {k: d["pv"][k] for k in ("benchmark", "joint_diagnostic")},
        "hashes": [digest(f) for f in (candidate, bf16, manifest)],
        "rows": rows,
    }


def verify(d):
    validate_sources(d)
    assert d["pv"]["benchmark"]["file"] == "block11.json"
    assert len(d["hashes"]) == 3 and all(len(s) == 64 for s in d["hashes"])
    rows = d["rows"]
    assert len(rows) == len({r["item"] for r in rows}) == 64
    for j, r in enumerate(rows):
        assert (r["index"], r["first"], r["tensors"]) == (j, ARMS[(j // 4 + j) % 2], 288)
        for label in ARMS:
            a, b, n = r[label]
            assert a in (0, 1) and 0 <= b <= 1 and 0 <= n <= 128
            if a:
                assert b == 1
            time_ok(r["elapsed"][label])
        assert 0 <= r["over"] <= 288 and (r["largest"][0] >= 0.01) == bool(r["over"])
        assert r["dn"] > 0 and math.sqrt(r["de"] / r["dn"]) <= r["largest"][0] + 1e-7
    results = np.array([[r[l][:2] for l in ARMS] for r in rows])
    gain = results[:, 1] - results[:, 0]
    timings = np.array([[r["elapsed"][l] for l in ARMS] for r in rows])
    trials = np.random.default_rng(122111).integers(0, len(rows), (5000, len(rows)))
    return {
        "n": len(rows),
        "correct": results[:, :, 0].sum(axis=0).astype(int).tolist(),
        "f1": results[:, :, 1].mean(axis=0).tolist(),
        "change_pp": (100 * gain.mean(axis=0)).tolist(),
        "ci": np.quantile(100 * gain[trials].mean(axis=1), [0.025, 0.975], axis=0).tolist(),
        "new": int((gain[:, 0] > 0).sum()),
        "lost": int((gain[:, 0] < 0).sum()),
        "time_ms": np.median(timings, axis=0).tolist(),
        "paired_saved_ms": np.median(timings[:, 0] - timings[:, 1], axis=0).tolist(),
        "tensors": len(rows) * 288,
        "over": sum(r["over"] for r in rows),
        "peak": max(r["largest"][0] for r in rows),
        "global_l2": math.sqrt(sum(r["de"] for r in rows) / sum(r["dn"] for r in rows)),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--bf16", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.candidate:
        data = select(args.candidate, args.bf16, args.manifest)
        verify(data)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(verify(read(args.out)), indent=2, allow_nan=False))
