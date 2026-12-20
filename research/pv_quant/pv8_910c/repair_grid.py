"""Expand the four-way C8 / mixed PV by recovery-schedule comparison.

The first, selected 64-question block is kept in its original file. All cases
are revalidated, and the other 323 questions are also reported separately.
Only block 06 has three items. Use --make-tail in the runner source directory
to generate its launcher without changing the initializer, timers or scorer.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import repair_model_audit as audit

ROOT = audit.REPORT / "grid"
ARMS = audit.ARMS
SOURCES = audit.BASE
BASE = SOURCES / "repair_panel.py"
PILOT = audit.REPORT / "panel.json"
TRIALS = [(0, 2), (1, 3), (0, 1), (2, 3), (0, 3)]


def tail_source():
    s = BASE.read_text(encoding="utf8")
    marker = '        assert spec["indices"] == list(range(64)) and spec["reps"] == 1'
    assert s.count(marker) == 1
    replacement = (
        '        assert cfg["benchmark"]["file"] == "block06.json"\n'
        '        assert cfg["benchmark"]["count"] == 3\n'
        '        assert spec["indices"] == list(range(3)) and spec["reps"] == 1'
    )
    return s.replace(marker, replacement).encode()


def checked(i, d):
    s = d["pv"]["repair"]
    n = 64 if i < 6 else 3
    assert 0 <= i < 7 and d["pv"]["benchmark"]["file"] == f"block{i:02}.json"
    assert d["pv"]["benchmark"]["count"] == n
    assert s["reps"] == s["span"] == 1 and s["indices"] == list(range(n))
    expected = audit.digest(BASE) if i < 6 else hashlib.sha256(tail_source()).hexdigest()
    assert s["scoring"] == expected and s["scorer"] == audit.digest(SOURCES / "paired_tasks.py")
    assert len(d["panel"]) == len(d["original"]) == 64
    rows = audit.verify(d)
    for detail, info in zip(rows, d["repair_data"], strict=True):
        item = {
            "index": detail["index"],
            "item": info["item"],
            "counts": detail["counts"],
            "group": i,
            "times": detail["timing"],
            "equal": detail["same_tokens"],
            "peak": max(x["worst"] for x in info["checks"]),
        }
        outcomes = {}
        for k in ARMS:
            right, valid, length = info["samples"][0][k]["outcome"]
            assert type(right) is type(valid) is bool and (valid or not right)
            assert type(length) is int and 0 <= length <= 128
            outcomes[k] = [right, valid]
        item["scores"] = outcomes
        yield item


def describe(rows):
    n = len(rows)
    raw = np.array([[r["times"][arm] for arm in ARMS] for r in rows])
    scores = np.array([[r["scores"][arm] for arm in ARMS] for r in rows], dtype=np.int32)
    assert raw.shape == (n, 4, 3) and scores.shape == (n, 4, 2)
    assert np.isfinite(raw).all() and (raw > 0).all()
    times = {}
    for i, k in enumerate(ARMS):
        times[k] = {
            "median": np.median(raw[:, i], axis=0).tolist(),
            "p95": np.quantile(raw[:, i], 0.95, axis=0).tolist(),
            "correct": int(scores[:, i, 0].sum()),
            "valid": int(scores[:, i, 1].sum()),
        }
    rng = np.random.default_rng(1220123)
    idx = rng.integers(0, n, size=(5000, n), dtype=np.int32)
    diffs = {}
    for left, right in TRIALS:
        saved = raw[:, left] - raw[:, right]
        em = scores[:, right, 0] - scores[:, left, 0]
        medians = np.median(saved[idx], axis=1)
        percentile = np.quantile(raw[idx, left, 0], 0.95, axis=1) - np.quantile(
            raw[idx, right, 0], 0.95, axis=1
        )
        diffs[ARMS[left] + "_to_" + ARMS[right]] = {
            "median_saved": np.median(saved, axis=0).tolist(),
            "mean_saved": np.mean(saved, axis=0).tolist(),
            "wins": np.sum(saved > 0, axis=0).tolist(),
            "median_ci": np.quantile(medians, [0.025, 0.975], axis=0).tolist(),
            "p95_gain": times[ARMS[left]]["p95"][0] - times[ARMS[right]]["p95"][0],
            "p95_gain_ci": np.quantile(percentile, [0.025, 0.975]).tolist(),
            "gained": int((em > 0).sum()),
            "lost": int((em < 0).sum()),
            "accuracy_pp": float(100 * em.mean()),
            "accuracy_pp_ci": np.quantile(100 * em[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    rej = np.asarray([r["counts"] for r in rows])
    return {
        "n": n,
        "arms": times,
        "contrasts": diffs,
        "peak": max(r["peak"] for r in rows),
        "above": sum(r["peak"] >= 0.01 for r in rows),
        "same": [sum(int(r["equal"][v]) for r in rows) for v in ("c8", "mixed")],
        "rejections": rej.sum(axis=0).tolist(),
        "clean": (rej == 0).sum(axis=0).tolist(),
    }


def job_file(folder, i):
    return folder / f"block{i:02}.json.gz"


def export(i, source, reference, folder=ROOT):
    assert i != 5
    d = audit.export(source, reference)
    rows = list(checked(i, d))
    target = job_file(folder, i)
    folder.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(d, allow_nan=False, separators=(",", ":")).encode()
    with target.open("xb") as f:
        f.write(gzip.compress(raw, compresslevel=6, mtime=0))
    assert rows == list(checked(i, json.loads(gzip.decompress(target.read_bytes()))))
    return rows


def verify(folder=ROOT, pilot=PILOT):
    rows = []
    for i in range(7):
        d = (
            audit.load(pilot)
            if i == 5
            else json.loads(gzip.decompress(job_file(folder, i).read_bytes()))
        )
        rows.extend(checked(i, d))
    assert len(rows) == len({r["item"] for r in rows}) == 387
    hold = [r for r in rows if r["group"] != 5]
    assert len(hold) == 323
    return {"complete": describe(rows), "outside_initial_64": describe(hold)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", default=ROOT, type=Path)
    p.add_argument("--pilot", type=Path, default=PILOT)
    p.add_argument("--make-tail", type=Path)
    p.add_argument("--block", type=int)
    p.add_argument("--live", type=Path, nargs=2)
    args = p.parse_args()
    if args.make_tail:
        with args.make_tail.open("xb") as f:
            f.write(tail_source())
        return
    if args.live:
        stats = describe(export(args.block, *args.live, args.folder))
    else:
        stats = verify(args.folder, args.pilot)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    main()
