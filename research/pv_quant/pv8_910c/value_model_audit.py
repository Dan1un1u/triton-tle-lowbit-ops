"""Cross-check static development V calibration, separating the two paired runs.

The mixed PV comparison within each calibration is in-engine. Comparison
between the two calibrations is across different engine initializations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from mixed_depth import plan
from pack_results import read
from prepare_v_scale import DEVELOPMENT, REQUEST
from score_audit import TRIALS
from short_audit import BASE, adapter_digest, checked_row, data_plan, original, selected
from value_live import SCALES

OUT = BASE / "diagnostics" / "value_model.json"
ARMS = ("bf16", "c8", "mixed", "dev_c8", "dev_mixed")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proof(meta, spec, rows):
    assert spec["source"] == digest(BASE / "value_live.py")
    assert spec["protocol"] == "dev_value_per_channel_only"
    assert spec["capture"] == DEVELOPMENT and spec["request"] == REQUEST
    assert spec["request"] != meta["input_sha256"]
    assert spec["sha"] == SCALES
    assert len(spec["bench"]) == len(spec["overlay"]) == 64
    assert len(rows) == 2
    cases = {}
    for rank, group in enumerate(rows):
        assert group["rank"] == rank and len(group["layers"]) == 48
        for idx, info in enumerate(group["layers"]):
            layer, key, old, new, different = info
            assert layer == idx and all(len(x) == 64 for x in (key, old, new))
            assert (old != new) == (different != 0) and 0 <= different <= 256
            cases[rank, layer] = key, old, new, different
    assert any(n > 0 for _, _, _, n in cases.values())
    return cases


def sample(measure):
    assert measure["replays"] == [127, 127]
    times = measure["elapsed_ms"]
    assert len(times) == 3 and all(math.isfinite(t) and t > 0 for t in times)
    return [int(measure["correct"]), measure["token_f1"], measure["response_tokens"], times]


def collect(i, spec, frozen, trial, base):
    meta = read(BASE / "evidence" / "run.json")
    assert trial["value_diagnostic_only"] and trial["value_at_start"] == trial["value_at_end"]
    original(base, spec, meta)
    selected(frozen, spec, meta, adapter_digest(), plan())
    selected(trial, spec, meta, adapter_digest(), plan(), recalibrated=True)
    assert trial["physical_devices"] == frozen["physical_devices"] == meta["dies"]
    assert i in TRIALS and spec["file"] == f"block{i:02}.json"
    assert spec["count"] == 64
    config = trial["pv"]["v_calibration"]
    proof(meta, config, trial["value_at_end"])
    data = []
    for j, (current, new, ref) in enumerate(
        zip(frozen["tasks"], trial["tasks"], base["tasks"], strict=True)
    ):
        x, old = checked_row(j, current, ref, spec)
        z, changes = checked_row(j, new, ref, spec)
        assert x[:9] == z[:9]
        row = {
            "index": j,
            "block": i,
            "domain": x[2],
            "item": x[4],
            "cluster": x[5],
            "bf16": sample(ref),
        }
        for k, rec, errors in (("", current, old), ("dev_", new, changes)):
            row[k + "c8"] = sample(rec["frozen"])
            row[k + "mixed"] = sample(rec["int8"])
            for w in errors:
                assert math.isfinite(w[4] + w[5]) and w[4] >= 0 and w[5] > 0
                assert math.isclose(w[6], math.sqrt(w[4] / w[5]), rel_tol=1e-5)
            row[k + "pv_errors"] = {
                "n": len(errors),
                "d2": sum(t[4] for t in errors),
                "n2": sum(t[5] for t in errors),
                "worst": max(t[6] for t in errors),
                "over": sum(t[6] >= 0.01 for t in errors),
                "rejected": sum(t[8] for t in errors),
                "flags": sum(t[9] for t in errors),
            }
        data.append(row)
    return {"spec": spec, "v_calibration": config, "device": trial["value_at_end"], "data": data}


def analyze(items):
    n = len(items)
    assert len({r["item"] for r in items}) == n
    report = {}
    for arm in ARMS:
        arr = [x[arm] for x in items]
        assert all(t[0] in (0, 1) and 0 <= t[1] <= 1 and 0 <= t[2] <= 128 for t in arr)
        assert all(not t[0] or math.isclose(t[1], 1.0) for t in arr)
        assert all(len(t[3]) == 3 and all(0 < z < 1e6 for z in t[3]) for t in arr)
        report[arm] = {
            "n": n,
            "em": sum(t[0] for t in arr),
            "f1": sum(t[1] for t in arr) / n,
            "prefill_ms": median(t[3][0] for t in arr),
        }
    for key in ("pv_errors", "dev_pv_errors"):
        arr = [r[key] for r in items]
        for y in arr:
            assert y["n"] == 288 and 0 <= y["over"] <= 288 and y["d2"] >= 0 and y["n2"] > 0
            assert math.isfinite(y["d2"] + y["n2"]) and y["worst"] >= 0
            assert math.sqrt(y["d2"] / y["n2"]) <= y["worst"] + 1e-7
            assert math.isfinite(y["worst"]) and (y["worst"] >= 0.01) == bool(y["over"])
        report[key] = {
            "over": sum(y["over"] for y in arr),
            "n": 288 * n,
            "worst": max(y["worst"] for y in arr),
            "relative": math.sqrt(sum(y["d2"] for y in arr) / sum(y["n2"] for y in arr)),
        }
    return report


def paired(items):
    # Resample SQuAD by article and HotpotQA by query within each source.
    groups = {"squad": {}, "hotpot": {}}
    for i, r in enumerate(items):
        domain = r["domain"]
        key = r["cluster"] if domain == "squad" else r["item"]
        groups[domain].setdefault(key, []).append(i)
    rng = np.random.default_rng(192712)
    report = {}
    for b, c in (
        ("c8", "mixed"),
        ("dev_c8", "dev_mixed"),
        ("c8", "dev_c8"),
        ("mixed", "dev_mixed"),
        ("bf16", "dev_mixed"),
    ):
        diff = np.asarray([[x[c][j] - x[b][j] for j in range(2)] for x in items])
        # Keep the two sources equally weighted in *every* resample, even
        # when the resampled SQuAD articles contribute unequal question counts.
        assert all(sum(map(len, arr.values())) * 2 == len(items) for arr in groups.values())
        means = []
        for arr in groups.values():
            rows = np.asarray([[*diff[v].sum(axis=0), len(v)] for v in arr.values()])
            draw = rows[rng.integers(0, len(rows), size=(5000, len(rows)))].sum(axis=1)
            means.append(draw[:, :2] / draw[:, 2:3])
        lower, upper = np.quantile(100 * np.mean(means, axis=0), [0.025, 0.975], axis=0)
        report[b + "-to-" + c] = {
            "delta_pp": (100 * diff.mean(axis=0)).tolist(),
            "low": lower.tolist(),
            "high": upper.tolist(),
            "paired_in_engine": (b, c) in (("c8", "mixed"), ("dev_c8", "dev_mixed")),
        }
    return report


def compare_scales(baseline, current):
    # Each launch recalibrates its original cache. Preserve that equality test
    # as an explicit outcome. The development table *must* match bitwise.
    assert set(baseline) == set(current) == {(r, layer) for r in range(2) for layer in range(48)}
    by_rank = []
    for rank in range(2):
        result = {}
        for col, key in enumerate(("k", "v_before", "v_development", "values_changed")):
            result[key] = [i for i in range(48) if baseline[rank, i][col] != current[rank, i][col]]
        assert result["v_development"] == []
        by_rank.append(result)
    return {"initial_scales_match": baseline == current, "different_layers": by_rank}


def check(doc, require_initial_match=False):
    assert len(doc) == len(TRIALS)
    meta = read(BASE / "evidence" / "run.json")
    prev = None
    comparisons = {}
    items = []
    for k, rec in zip(TRIALS, doc, strict=True):
        assert len(rec["data"]) == rec["spec"]["count"] == 64
        assert rec["spec"]["file"] == f"block{k:02}.json"
        assert all(len(v) == 64 for v in rec["records"]) and len(rec["records"]) == 3
        scales = proof(meta, rec["v_calibration"], rec["device"])
        if prev is None:
            prev = scales
        comparison = compare_scales(prev, scales)
        comparisons[str(k)] = comparison
        if require_initial_match:
            assert comparison["initial_scales_match"], comparison
        for j, row in enumerate(rec["data"]):
            assert row["index"] == j and row["block"] == k
            assert row["domain"] == ("squad" if k < 8 else "hotpot")
            items.append(row)
    return {"initial_vs_first": comparisons, "all": analyze(items), "contrast": paired(items)} | {
        d: analyze([x for x in items if x["domain"] == d]) for d in ("squad", "hotpot")
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--require-initial-match",
        action="store_true",
        help="Reject independent runs with different original scale hashes.",
    )
    for name in ("bf", "mixed", "cal"):
        p.add_argument("--" + name, type=Path, nargs=len(TRIALS))
    a = p.parse_args()
    if a.manifest:
        batches = data_plan(read(a.manifest))
        out = []
        for i, b, f, t in zip(TRIALS, a.bf, a.mixed, a.cal, strict=True):
            one = collect(i, batches[i], read(f), read(t), read(b))
            one["records"] = [digest(x) for x in (b, f, t)]
            out.append(one)
        check(out, a.require_initial_match)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        with a.out.open("x", encoding="ascii", newline="\n") as fp:
            fp.write(
                json.dumps(out, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
            )
    print(json.dumps(check(read(a.out), a.require_initial_match), indent=2, allow_nan=False))
