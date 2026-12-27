"""Measure real job budgets from untouched runner output directories.

These elapsed times include setup, use filesystem mtimes and can include
gaps. They are for planning only, never for ranking kernel performance.
Only offsets, counts, pair digests and totals are exported.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


def fingerprint(pairs):
    matches = sorted(pairs)
    if not matches or len(set(x for x, _ in matches)) != len(matches):
        raise ValueError("Expected distinct prompts in one job")
    h = hashlib.sha256()
    for x, y in matches:
        if not len(x) == len(y) == 64:
            raise ValueError("Expected two SHA-256 digests")
        h.update(bytes.fromhex(x + y))
    return h.hexdigest()


def measure(folder):
    start = (folder / "run.json").stat().st_mtime_ns
    results = [
        folder / (k + ".json")
        for k in ("requests", "grid", "pressure")
        if (folder / (k + ".json")).is_file()
    ]
    if len(results) != 1:
        raise ValueError(f"Expected one supported result in {folder.name}")
    path = results[0]
    finish = path.stat().st_mtime_ns
    records = json.loads(path.read_bytes())
    if not records["complete"] or finish <= start:
        raise ValueError("Use a completed original run, before any copies or edits")
    values = records["samples"]
    role = records.get("arm")
    if path.stem != "requests" or role == "pv":
        role = str(int(records["variant"]))
    elif role not in ("native", "bf16", "frozen"):
        raise ValueError("Unknown control")
    info = dict(
        kind=path.stem,
        role=role,
        n=len(values),
        io=fingerprint((r["input_hash"], r["output_hash"]) for r in values),
    )
    if path.stem == "requests":
        durations = [s["wall_s"] for s in values]
        if not all(math.isfinite(d) and d > 0 for d in durations):
            raise ValueError("Missing request timing")
        info["requests_s"] = round(math.fsum(durations), 6)
        if info["requests_s"] > (finish - start) / 1e9:
            raise ValueError("Check timestamp provenance")
    return start, finish, info


def collect(dirs):
    choices = [Path(x).resolve(strict=True) for x in dirs]
    if not choices or len(set(choices)) != len(choices):
        raise ValueError("Provide distinct completed jobs")
    times = sorted((measure(f) for f in choices), key=lambda t: t[:2])
    base = times[0][0]
    jobs = [
        dict(start_ms=round((a - base) / 1e6), end_ms=round((b - base) / 1e6), **m) for a, b, m in times
    ]
    return dict(
        jobs=jobs,
        sum_ms=sum(t["end_ms"] - t["start_ms"] for t in jobs),
        elapsed_ms=max(t["end_ms"] for t in jobs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.jobs), indent=2, allow_nan=False))
