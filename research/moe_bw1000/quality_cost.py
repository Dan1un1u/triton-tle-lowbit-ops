"""M265. Bound cold-start time for the 16-item development check only.

Never use pool throughput as an inference measurement. The single control
is historical. Its log only resolves the end of the sixteenth request to an
interval between two timestamps. Use original job folders, not copied files.
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from math import ceil, floor
from pathlib import Path
import re

import quality_only as q


def bracket(lines, start, arm="native"):
    """Return conservative seconds from device receipt to the 16th answer."""
    marker = next(i for i, line in enumerate(lines) if line.startswith(f"{arm} 15 "))
    assert [int(line.split()[1]) for line in lines[:marker+1]
            if line.startswith(arm+" ")] == list(range(-1,16))

    def stamp(sequence):
        for line in sequence:
            match = re.search(r"\bINFO (\d\d-\d\d \d\d:\d\d:\d\d) ", line)
            if not match:
                continue
            for year in (start.year, start.year+1):
                t = datetime.strptime(f"{year}-{match[1]}", "%Y-%m-%d %H:%M:%S")
                age = (t.replace(tzinfo=start.tzinfo)-start).total_seconds()
                if 0 < age < 7200:
                    return age
        raise ValueError("No nearby timestamp in the original log")
    low, high = stamp(reversed(lines[:marker])), stamp(lines[marker+1:])+1.
    assert 0 < low < high and high-low <= 30.
    return [floor(low), ceil(high)]


def log_data(folder):
    start = (folder/"device.txt").stat().st_mtime
    lines = (folder/"native.log").read_text(errors="replace").splitlines()
    seconds, = re.findall(r"Loading weights took ([0-9.]+) seconds", "\n".join(lines))
    return start, lines, float(seconds)


def report(reference, parallel, offset):
    rec = q.read(parallel/"quality.json")
    assert rec["quality_only"] and not rec["timing_eligible"] and not rec["independent"]
    assert rec["arm"] == "native" and rec["prompts"] == 16
    assert len(rec["boards"]) == len(rec["receipts"]) == 2
    assert rec["frozen_digest"] == q.sha(reference/"requests.json")
    before = q.collect(reference)[0]
    dev = q.development(before)
    assert set(dev) == {(r["shard"],r["index"]) for r in before["samples"][:16]}
    zone = timezone(timedelta(hours=offset))
    start, lines, single_load = log_data(reference)
    if len(before["samples"]) == 16:
        elapsed = (reference/"requests.json").stat().st_mtime - start
        assert 0 < elapsed < 7200
        bounds = [floor(elapsed), ceil(elapsed)]
    else:
        bounds = bracket(lines, datetime.fromtimestamp(start, zone))
    begins, ends, loading, parts = [], [], [], []
    for i, receipt in enumerate(rec["receipts"]):
        folder = parallel / f"worker-{i}"
        assert receipt == q.sha(folder/"requests.json")
        stamp, _, duration = log_data(folder)
        begins.append(stamp)
        ends.append((folder/"requests.json").stat().st_mtime)
        loading.append(duration)
        parts.append((q.collect(folder)[0], [0]))
    check = q.merge(before, parts)
    assert all(rec[k] == v for k, v in check.items())
    elapsed = max(ends)-min(begins)
    assert 0 < elapsed <= rec["batch_elapsed_s"] + 1 and max(begins) < min(ends)
    return dict(development_only=True, timing_eligible=False, paired_timing=False,
                prompts=16, control=rec["frozen_digest"], receipts=rec["receipts"],
                single_load_s=single_load, parallel_load_s=loading,
                single_first_16_interval_s=bounds, parallel_to_saved_s=round(elapsed,2),
                pool_elapsed_s=rec["batch_elapsed_s"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("reference", type=Path)
    p.add_argument("parallel", type=Path)
    p.add_argument("--log-utc-offset", type=int, required=True)
    a = p.parse_args()
    print(json.dumps(report(a.reference, a.parallel, a.log_utc_offset), indent=2))
