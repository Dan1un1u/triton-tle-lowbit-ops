"""Validate the two-factor live comparison, preserving repeated measures per request."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import median

from matched_fast import PINS
from mixed_depth import plan
from policy_audit import config
from repair_live import ARMS, ORDERS
from repair_stats import BASE, REPORT, digest, load, sources

LENGTHS = (16384, 24576, 32768)


def proof(record, rank, narrow, low, span, timed):
    expected = {
        (c, (("pv16" if c == 16384 else "pv3") if use_low else ("f16" if c == 16384 else "s8")))
        for c in LENGTHS
        for use_low in ((low,) if timed else (True, False))
    }
    if timed:
        r, hits, entries = record
        assert r == rank and hits == (144 if low else 0)
        if not narrow:
            assert not entries
            return {}
    else:
        assert record["rank"] == rank and record["tensors"] == 144
        assert 0 <= record["worst"] < 0.01
        entries = record["match"]
    assert {(row[0], row[1]) for row in entries} == expected
    if timed:
        assert len(entries) == 3
    found = {}
    for entry in entries:
        ctx, mode, step, *tail = entry
        assert step == span
        if timed:
            assert not tail
        else:
            (indices,) = tail
            assert indices == sorted(set(indices)) and all(0 <= i < 1024 for i in indices)
            # Extra calls, if any, can be the independent union-mask test.
            found.setdefault((ctx, mode), len(indices))
    return found


def check_item(item, settings, pos):
    idx = settings["indices"][pos]
    assert idx == item["index"] and len(item["request"]) == 64
    span = settings["span"]
    assert len(item["checks"]) == 2
    counts = [proof(z, i, True, None, span, False) for i, z in enumerate(item["checks"])]
    assert len(item["samples"]) == settings["reps"]
    data = {k: [] for k in ARMS}
    generated = {"c8": 0, "mixed": 0}
    for i, trial in enumerate(item["samples"]):
        assert trial["order"] == ORDERS[(i + pos) % 4]
        for s in ARMS:
            x = trial[s]
            assert x["replays"] == [127, 127] and len(x["trace"]) == 2
            for k, w in enumerate(x["trace"]):
                proof(w, k, s.endswith("_narrow"), s.startswith("mixed"), span, True)
            v = x["elapsed"]
            assert len(v) == 3 and all(math.isfinite(t) and t > 0 for t in v)
            assert v[0] + v[1] <= v[2] + 1 and len(x["generated"]) == 64
            data[s].append(v)
        for k in generated:
            generated[k] += int(trial[k]["generated"] == trial[k + "_narrow"]["generated"])
    t = {k: [median(col) for col in zip(*v, strict=True)] for k, v in data.items()}
    contrasts = {}
    for a, b in (
        ("c8", "c8_narrow"),
        ("mixed", "mixed_narrow"),
        ("c8_narrow", "mixed_narrow"),
        ("c8", "mixed_narrow"),
    ):
        saved = [left[0] - right[0] for left, right in zip(data[a], data[b], strict=True)]
        contrasts[a + "-" + b] = [median(saved), sum(z > 0 for z in saved)]
    return {
        "index": idx,
        "counts": [
            sum(
                n
                for worker in counts
                for (_, mode), n in worker.items()
                if mode.startswith("pv") == low
            )
            for low in (False, True)
        ],
        "timing": t,
        "prefill_saved_wins": contrasts,
        "same_tokens": generated,
    }


def verify(rec):
    cfg, spec = rec["config"], rec["pv"]
    meta = load(BASE / "evidence" / "run.json")
    config(cfg, meta, False)
    assert rec["shadow_only"] and rec["physical_board"] == meta["board"]
    assert rec["physical_devices"] == meta["dies"] and spec["depth_policy"] == plan()
    assert spec["no_expand"] and spec["natural"] and not spec["capture"]
    assert spec["sha"] == PINS["pv8"] and spec["three_sha"] == PINS["three"]
    assert spec["mid_sha"] == meta["binaries"]["pv8_16"]
    assert spec["baseline"] == meta["binaries"]["c8_s8"]
    assert spec["benchmark"] in meta["benchmark"]["batches"]
    assert spec["layers"] == list(range(48)) and spec["contexts"] == list(LENGTHS)
    r = spec["repair"]
    assert r["driver"] == digest(BASE / "repair_live.py")
    assert r["source"] == digest(BASE / "guard_workers.py")
    assert r["orders"] == ORDERS and r["layer"] == 2
    assert r["span"] in (1, 2, 4, 8, 16) and r["reps"] in (1, 4, 8, 12, 16)
    assert len(rec["repair_data"]) == len(r["indices"]) == len(set(r["indices"]))
    pairs, counts, _, _ = sources()
    indices = {
        int(z["index"]): key for key, z in pairs.items() if z["block"] == spec["benchmark"]["file"]
    }
    summary = []
    for pos, entry in enumerate(rec["repair_data"]):
        idx = entry["index"]
        assert entry["item"] == indices[idx]
        row = check_item(entry, r, pos)
        row["historical_rejects"] = counts[entry["item"]]
        summary.append(row)
    return summary


def keep(path):
    doc = load(path)
    assert doc["shadow_only"] and len(doc["pv_shadow"]) == 2
    out = {
        k: doc[k]
        for k in (
            "physical_board",
            "physical_devices",
            "shadow_only",
            "pv",
            "config",
            "repair_data",
        )
    }
    out["config"] = {
        k: doc["config"][k]
        for k in (
            "graph",
            "checkpoint_index_sha256",
            "input_tokens",
            "prefill_chunk",
            "output_tokens",
            "decode_prefix",
            "input_token_sha256",
        )
    }
    model = doc["config"]["config"]
    out["config"]["config"] = {k: model[k] for k in ("model", "tensor_parallel_size")}
    out["config"]["versions"] = {"vllm": doc["config"]["versions"]["vllm"]}
    # Tie request hashes back to an earlier, fully validated first pass.
    out["original"] = digest(path)
    return out


def export(path, reference):
    out = keep(path)
    ref = load(reference)
    assert ref["pv"]["benchmark"] == out["pv"]["benchmark"]
    for row in out["repair_data"]:
        x = ref["tasks"][row["index"]]
        assert x["input_sha"] == row["request"]
        row["item"] = hashlib.sha256(x["id"].encode()).hexdigest()[:16]
    out["panel"] = digest(reference)
    verify(out)
    return out


def paired(data):
    # Draw complete requests, retaining all four arms in each replicate.
    # Report request contrasts separately from individual launch times.
    rows = verify(data)
    cfg = data["pv"]["repair"]
    assert cfg["indices"] == list(range(64)) and cfg["reps"] == 1
    assert cfg["scoring"] == digest(BASE / "repair_panel.py")
    assert cfg["scorer"] == digest(BASE / "paired_tasks.py")
    tasks = [x["samples"][0] for x in data["repair_data"]]
    scores = {}
    for arm in ARMS:
        outcomes = [x[arm]["outcome"] for x in tasks]
        for correct, valid, tokens in outcomes:
            assert type(correct) is type(valid) is bool
            assert (not correct or valid) and 0 <= tokens <= 128
        scores[arm] = {
            "correct": sum(x[0] for x in outcomes),
            "valid": sum(x[1] for x in outcomes),
            "median_length": median(x[2] for x in outcomes),
        }
    samples = tuple(x["timing"] for x in rows)
    assert len(samples) == 64
    rnd = random.Random(26_12_20)
    draws = [rnd.choices(range(64), k=64) for _ in range(5000)]
    result = {
        "scores": scores,
        "per_arm_ms": {k: [median(x[k][j] for x in samples) for j in range(3)] for k in ARMS},
        "same_tokens": {k: sum(t["same_tokens"][k] for t in rows) for k in ("c8", "mixed")},
        "peak_l2": max(c["worst"] for t in data["repair_data"] for c in t["checks"]),
        "max_rejected": max(x["counts"][1] for x in rows),
        "total_rejected": sum(x["counts"][1] for x in rows),
        "contrasts": {},
    }
    for baseline, candidate in (
        ("c8", "c8_narrow"),
        ("mixed", "mixed_narrow"),
        ("c8_narrow", "mixed_narrow"),
        ("c8", "mixed"),
        ("c8", "mixed_narrow"),
    ):
        contrast = {}
        for j, label in enumerate(("prefill", "decode", "wall")):
            changes = [x[baseline][j] - x[candidate][j] for x in samples]
            trial = sorted(median(changes[k] for k in draw) for draw in draws)
            contrast[label] = {
                "median_gain": median(changes),
                "mean_gain": sum(changes) / 64,
                "positive": sum(x > 0 for x in changes),
                "ci": [trial[125], trial[4874]],
            }
        wins = [int(x[candidate]["outcome"][0]) - int(x[baseline]["outcome"][0]) for x in tasks]
        changed = sorted(sum(wins[j] for j in draw) / 64 for draw in draws)
        contrast["task"] = {
            "wins": wins.count(1),
            "losses": wins.count(-1),
            "delta": sum(wins) / 64,
            "ci": [changed[125], changed[4874]],
        }
        result["contrasts"][baseline + "-" + candidate] = contrast
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", type=Path, nargs=2)
    p.add_argument("--path", type=Path, default=REPORT / "model.json")
    p.add_argument("--paired", action="store_true", help="Analyze the complete 64-question panel")
    a = p.parse_args()
    if a.live:
        output = export(*a.live)
        a.path.parent.mkdir(exist_ok=True, parents=True)
        with a.path.open("x", encoding="utf8", newline="\n") as fp:
            fp.write(json.dumps(output, indent=2, allow_nan=False) + "\n")
    method = paired if a.paired else verify
    print(json.dumps(method(load(a.path)), indent=2, allow_nan=False))
