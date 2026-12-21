"""Paired K scale diagnostics on the same mixed-PV runtime and requests."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

import key_live
import mixed_depth
import short_audit as qa
from pack_results import read

BASE = Path(__file__).resolve().parent
OUT = BASE / "diagnostics" / "key_scale.json"
LABELS = ("stock_k", "dev_k")


def digest(name):
    return sha256(Path(name).read_bytes()).hexdigest()


def tables(doc):
    assert doc["key_study"]
    block = doc["tables"]
    assert set(block) == set(LABELS)
    hashes = {}
    for tag in LABELS:
        group = block[tag]
        assert len(group) == 2
        for idx, trial in enumerate(group):
            assert trial["rank"] == idx and trial["mode"] == tag and trial["layers"] == 48
            assert len(trial["k"]) == len(trial["v"]) == 64
            assert 0 < trial["change"] <= 48 * 256
            assert 0 < trial["relative"] < 1e6
        hashes[tag] = [entry["k"] for entry in group]
    for old, new in zip(block["stock_k"], block["dev_k"], strict=True):
        assert old["v"] == new["v"] and old["k"] != new["k"]
        assert old["change"] == new["change"] and old["relative"] == new["relative"]
    return hashes


def time_ok(arr):
    assert len(arr) == 3 and all(math.isfinite(v) and v > 0 for v in arr)
    assert arr[2] >= arr[0] + arr[1]


def check_row(t, i, ref, ids, *, kind="squad", labels=LABELS):
    for k in ("input_sha", "id", "index", "kind", "tokens", "length_bin", "difficulty"):
        assert t[k] == ref[k], k
    assert t["kind"] == kind and t["tokens"] == 32768 and t["index"] == i and t["suite"] == 0
    assert t["order"] == list(labels)[:: 1 - 2 * ((i // 4 + i) % 2)]
    assert t["check_table"] == ids[labels[1]]
    row = {
        "item": sha256((t["id"] + "/" + t["input_sha"]).encode()).hexdigest()[:20],
        "article": t["length_bin"][:16],
        "index": i,
        "first": t["order"][0],
    }
    row["elapsed"] = {}
    for label in labels:
        x = t[label]
        row["elapsed"][label] = x["elapsed_ms"]
        time_ok(x["elapsed_ms"])
        assert x["table"] == ids[label]
        assert x["hits"] == [144, 144] and x["replays"] == [127, 127]
        assert len(x["answer_sha"]) == 64 and type(x["correct"]) is bool
        assert 0 <= x["token_f1"] <= 1 and 0 <= x["response_tokens"] <= 128
        row[label] = [int(x["correct"]), x["token_f1"], x["response_tokens"]]
    seen = set()
    proof = {(r, layer, ctx): x for r, layer, ctx, x in t.get("guard_proofs", [])}
    assert len(proof) == len(t.get("guard_proofs", []))
    de = dn = 0.0
    largest = (-1, None)
    over = reject = flips = 0
    for rank, layer, ctx, e, n, l2, q99, rj, flag in t["audit"]:
        key = (rank, layer, ctx)
        assert key not in seen
        seen.add(key)
        qa.checked_proof(flag, proof.pop(key, None))
        assert min(e, q99, rj, flag) >= 0 and n > 0 and math.isfinite(e + n + l2 + q99)
        assert math.isclose(l2, math.sqrt(e / n), rel_tol=1e-5)
        de += e
        dn += n
        largest = max(largest, (l2, key))
        over += int(l2 >= 0.01)
        reject += rj
        flips += flag
    assert not proof and seen == qa.KEYS
    row.update(
        tensors=len(seen), de=de, dn=dn, largest=largest, over=over, reject=reject, guard=flips
    )
    return row


def one(k, live, other):
    assert k in (0, 7)
    d, base = read(live), read(other)
    spec = d["pv"]["benchmark"]
    assert spec["file"] == f"block{k:02}.json" and spec["count"] == 64
    m = read(BASE / "evidence" / "run.json")
    qa.selected(d, spec, m, qa.adapter_digest(), mixed_depth.plan())
    qa.original(base, spec, m)
    p = d["pv"]["key_diagnostic"]
    assert p["source"] == digest(BASE / "key_live.py") and p["input_hash"] == key_live.REQUEST
    assert p["scale"] == key_live.SCALES and p["calibration"] == key_live.SCHEME
    ids = tables(d)
    q = [
        check_row(t, i, y, ids)
        for i, (t, y) in enumerate(zip(d["tasks"], base["tasks"], strict=True))
    ]
    assert len(q) == 64
    return {
        "source": [digest(f) for f in (live, other)],
        "tables": d["tables"],
        "key_study": True,
        "study": p,
        "batch": k,
        "rows": q,
    }


def stats(records):
    dev = None
    allrows = []
    for r in records:
        assert r["study"]["source"] == digest(BASE / "key_live.py")
        assert r["study"]["scale"] == key_live.SCALES
        ids = tables(r)
        assert dev is None or dev == ids["dev_k"]
        dev = ids["dev_k"]
        assert len(r["rows"]) == 64
        for i, x in enumerate(r["rows"]):
            assert x["tensors"] == 288 and x["index"] == i
            assert x["first"] == LABELS[(i // 4 + i) % 2]
            assert math.isfinite(x["de"] + x["dn"] + x["largest"][0]) and x["dn"] > 0
            assert 0 <= math.sqrt(x["de"] / x["dn"]) <= x["largest"][0] + 1e-7
            assert 0 <= x["over"] <= 288 and (x["largest"][0] >= 0.01) == bool(x["over"])
            for tag in LABELS:
                time_ok(x["elapsed"][tag])
                c, f, t = x[tag]
                assert c in (0, 1) and 0 <= f <= 1 and 0 <= t <= 128
            allrows.append(x)
    assert len({x["item"] for x in allrows}) == len(allrows)
    vals = np.array([[x[tag][:2] for tag in LABELS] for x in allrows])
    delta = vals[:, 1] - vals[:, 0]
    groups = {}
    for j, x in enumerate(allrows):
        groups.setdefault(x["article"], []).append(j)
    a = np.array([[*delta[v].sum(axis=0), len(v)] for v in groups.values()])
    draws = a[np.random.default_rng(21210).integers(0, len(a), (5000, len(a)))].sum(axis=1)
    elapsed = np.array([[x["elapsed"][tag] for tag in LABELS] for x in allrows])
    return {
        "n": len(vals),
        "time_median_ms": np.median(elapsed, axis=0).tolist(),
        "paired_saved_ms": np.median(elapsed[:, 0] - elapsed[:, 1], axis=0).tolist(),
        "faster": (elapsed[:, 0] > elapsed[:, 1]).sum(axis=0).astype(int).tolist(),
        "correct": vals[:, :, 0].sum(axis=0).astype(int).tolist(),
        "f1": vals[:, :, 1].mean(axis=0).tolist(),
        "delta_pp": (100 * delta.mean(axis=0)).tolist(),
        "ci": np.quantile(100 * draws[:, :2] / draws[:, 2:], [0.025, 0.975], axis=0).tolist(),
        "gains": int((delta[:, 0] > 0).sum()),
        "losses": int((delta[:, 0] < 0).sum()),
        "tensors": len(vals) * 288,
        "worst": max(x["largest"][0] for x in allrows),
        "over": sum(x["over"] for x in allrows),
        "global_l2": math.sqrt(sum(x["de"] for x in allrows) / sum(x["dn"] for x in allrows)),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path)
    p.add_argument("--bf", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.runs:
        assert len(args.runs) in (1, 2)
        data = [
            one(i, d, x)
            for i, d, x in zip((0, 7)[: len(args.runs)], args.runs, args.bf, strict=True)
        ]
        stats(data)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    results = read(args.out)
    assert [r["batch"] for r in results] in ([0], [0, 7])
    print(json.dumps(stats(results), indent=2, allow_nan=False))
