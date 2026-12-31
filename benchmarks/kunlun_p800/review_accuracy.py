"""Recompute the P800 independent natural-generation comparison from pinned Git data."""

import csv
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
STUDY = "a27291d855bec349b5c15bc500bf2a1b6ebb8305"
LOCK = "a448d2d5a9f25ba845a1769aca1fcdb806a95631"
RELEASE = ROOT / "baselines/kunlun_p800/qwen3-30b-20261229/independent.json"
TASKS = {"hotpot": 240, "squad": 84, "lookup": 252}
# For EF, table 24 clears the integer PV regions. Both arms use integer QK.
TABLES = {"A": "", "B": "", "E": "24", "F": "29"}
TIMES = ("prefill_s", "decode_s", "wall_s")


def blob(name, commit=STUDY):
    # Never import a research driver into the production workspace.
    path = f"{commit}:research/accuracy_p800/{name}"
    result = subprocess.run(["git", "cat-file", "blob", path], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise ValueError(f"Missing {path}. Fetch research/accuracy-attribution-p800 "
                         "from the project upstream with its history.")
    return result.stdout


def verify_runs(record, locked, binaries):
    lock = json.loads(locked)
    runs = record["runs"]
    if any(lock["sampling"][task] != count for task, count in TASKS.items()):
        raise ValueError("Unexpected locked task population")
    engines = {"A": "bf16", "B": "w8a8", "EF": "portable"}
    if record["same_physical_device"] is not True or set(runs) != {"fresh" + x for x in engines}:
        raise ValueError("Expected three runs on one physical device")
    for arms, engine in engines.items():
        run = runs["fresh" + arms]
        cfg = run["config"]
        if (cfg["arms"] != arms or cfg["engine"] != engine or cfg["panel"] != "unseen"
                or cfg["dataset"] != lock["manifest"] or cfg["timeline"] != lock["timeline"][arms]
                or cfg["drivers"]["lock.json"] != hashlib.sha256(locked).hexdigest()
                or run["n"] != sum(TASKS.values()) * len(arms) or run["vllm"] != "0.20.0"
                or run["graph"] != "FULL_DECODE_ONLY" or not cfg["pages"]):
            raise ValueError(f"{arms}: run disagrees with the validation protocol")
    ef = runs["freshEF"]
    if ef["audited_layers"] != 48 or ef["binaries"] != binaries or lock["binaries"] != binaries:
        raise ValueError("EF: check the MoE audit and the published P800 binaries")


def compare(rows, tasks=TASKS):
    """Join by case rather than submission order. Give each task the same weight."""
    cases = {}
    identities = {}
    pages = {}
    for r in rows:
        case, arm = int(r["case"]), r["arm"]
        group = "EF" if arm in ("E", "F") else arm
        if (arm not in TABLES or r["run"] != "fresh" + group or r["phase"] != "main"
                or r["table"] != TABLES[arm] or r["replays"] != "127" or r["correct"] not in ("0", "1")):
            raise ValueError(f"{case}/{arm}: unexpected run, phase, policy, replay count or score")
        slot = int(r["slot"])
        if slot != case % 4 or slot != int(r["seq"]) % 4 or pages.setdefault(slot, r["page"]) != r["page"]:
            raise ValueError(f"{case}/{arm}: inconsistent physical page order")
        key = (r["task"], r["input_sha256"], r["page"])
        if not all(key) or identities.setdefault(case, key) != key:
            raise ValueError(f"{case}/{arm}: mismatched task, input, page or slot")
        pair = cases.setdefault(case, {})
        if arm in pair:
            raise ValueError(f"{case}/{arm}: duplicate request")
        times = [float(r[k]) for k in TIMES]
        if not all(math.isfinite(t) and t > 0 for t in times) or sum(times[:2]) > times[2] + 0.0001:
            raise ValueError(f"{case}/{arm}: invalid time")
        pair[arm] = (int(r["correct"]), *times)

    if (set(cases) != set(range(sum(tasks.values())))
            or any(p.keys() != TABLES.keys() for p in cases.values())
            or len(set(pages.values())) != len(pages)
            or Counter(k[0] for k in identities.values()) != tasks
            or len({k[1] for k in identities.values()}) != len(cases)):
        raise ValueError("Incomplete four-arm comparison or incorrect task population")

    summary = {}
    for arm in TABLES:
        hits = [sum(p[arm][0] for i, p in cases.items() if identities[i][0] == task) for task in tasks]
        em = fmean(h / n for h, n in zip(hits, tasks.values()))
        ms = [1000 * fmean(p[arm][j] for p in cases.values()) for j in range(1, 4)]
        summary[arm] = (hits, em, ms)
    flips = Counter(p["F"][0] - p["E"][0] for p in cases.values())
    faster = sum(p["E"][-1] > p["F"][-1] for p in cases.values())
    return summary, flips, faster


def report():
    locked = blob("lock.json", LOCK)
    if locked != blob("lock.json"):
        raise ValueError("Validation lock changed after selection")
    runs = json.loads(blob("evidence/confirmation/runs.json"))
    verify_runs(runs, locked, json.loads(RELEASE.read_bytes())["binaries"])
    data = blob("evidence/confirmation/requests.csv").decode("utf-8")
    summary, flips, faster = compare(csv.DictReader(io.StringIO(data)))
    print("arm | hotpot | squad | lookup | macro EM | prefill ms | decode ms | wall ms | BF16/wall")
    base = summary["A"][2][-1]
    for arm, (hits, em, (prefill, decode, wall)) in summary.items():
        h, s, r = hits
        print(f"{arm} | {h} | {s} | {r} | {100 * em:.3f}% | {prefill:.2f} | "
              f"{decode:.2f} | {wall:.2f} | {base / wall:.4f}x")
    _, e_em, e = summary["E"]
    _, f_em, f = summary["F"]
    print(f"E -> F: {flips[1]} gained, {flips[-1]} lost, {(f_em - e_em) * 100:+.3f} pp, "
          f"F faster on {faster}/{sum(TASKS.values())} pairs")
    print(f"Cost of disabling INT8 PV: {e[-1] - f[-1]:.2f} ms ({(e[-1] / f[-1] - 1) * 100:.3f}%)")


if __name__ == "__main__":
    try:
        report()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"P800 accuracy review failed: {exc}")
