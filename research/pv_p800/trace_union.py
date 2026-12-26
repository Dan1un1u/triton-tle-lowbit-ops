"""Attribute sampled hardware-active intervals to K640 SDNN waves."""

from collections import Counter, defaultdict
import json
import sys
from pathlib import Path
from statistics import median

SYMBOL = "p800_history_640_depth3"
ENGINES = ("mac", "ew", "ds", "dmai", "dmao", "rs")


def span_union(spans):
    total = 0.0
    until = None
    for start, stop in sorted(spans):
        total += stop - (start if until is None else min(stop, max(start, until)))
        until = stop if until is None else max(until, stop)
    return total


def intervals_for_wave(raw, lo, hi):
    return [(max(a, lo), min(b, hi)) for a, b in raw if a < hi and b > lo]


records = json.loads(Path(sys.argv[1]).read_text())["traceEvents"]
starts = {}
tracks = defaultdict(lambda: defaultdict(list))
counts = Counter()
for record in sorted(records, key=lambda event: event.get("ts", 0)):
    category = record.get("cat", "")
    unit = record.get("args", {}).get("sdnn unit")
    kind = category.removeprefix("Sdnn").removesuffix("Duration").lower()
    if not category.endswith("Duration") or kind not in ENGINES or unit is None:
        continue
    timestamp = record["ts"]
    key = (unit, category, record.get("id"))
    if record["ph"] == "B":
        starts[key] = timestamp
    elif record["ph"] == "E":
        start = starts.pop(key, None)
        if start is not None and start < timestamp:
            tracks[unit][kind].append((start, timestamp))
            counts[unit] += 1
assert tracks, "No engine durations found"
result = {}
names = ("paired", "single")
if len(sys.argv)>3:
    names = tuple(f"{d}_{k}" for d in sys.argv[3:] for k in names)
for name in names:
    (marker,) = [r for r in records if r.get("name") == "P800_K640_WAVE_" + name.upper()]
    launches = sorted([
        r for r in records if r.get("cat") == "sdnn" and r.get("name") == SYMBOL
        and r.get("args", {}).get("nclusters") == 12
        and marker["ts"] <= r["ts"] < marker["ts"] + marker["dur"]
    ], key=lambda launch: launch["ts"])
    assert len(launches) == 12, (name, len(launches))
    sampled_units = {}
    for unit, engines in sorted(tracks.items()):
        rounds = []
        for index, launch in enumerate(launches):
            lo = launch["ts"]
            hi = lo + launch["dur"]
            spans = {kind: intervals_for_wave(engines[kind], lo, hi) for kind in ENGINES}
            active = {engine: span_union(track) for engine, track in spans.items()}
            if not all(active[k] for k in ("mac", "ew", "ds", "dmai", "dmao")):
                continue
            combined = span_union([span for engine in ENGINES for span in spans[engine]])
            mac_ew = span_union(spans["mac"] + spans["ew"])
            mac_ds = span_union(spans["mac"] + spans["ds"])
            mac_all = span_union(spans["mac"] + spans["ds"] + spans["ew"])
            # End relative to the last sampled MAC on this unit. Do not use
            # the full launch end to infer waiting on an individual unit.
            last = max(stop for _, stop in spans["mac"])
            retire = spans["rs"] + spans["dmao"]
            first = min(start for start, _ in spans["mac"])
            rounds.append(dict(
                mac_span_us=last-first,
                dmao_after_mac=span_union(intervals_for_wave(spans["dmao"],last,hi)),
                rs_after_mac=span_union(intervals_for_wave(spans["rs"],last,hi)),
                retire_after_mac=span_union(intervals_for_wave(retire,last,hi)),
                retire_overlap_mac=active["mac"]+span_union(retire)-span_union(retire+spans["mac"]),
                last_retire_lag_us=max(stop for _, stop in retire)-last,
                dmao_overlap_mac=active["mac"]+active["dmao"]-span_union(spans["dmao"]+spans["mac"]),
                index=index, wall_us=launch["dur"], **active,
                mac_ew_overlap=active["mac"] + active["ew"] - mac_ew,
                mac_ds_overlap=active["mac"] + active["ds"] - mac_ds,
                vector_or_shuffle_outside_mac=mac_all - active["mac"],
                ew_uncovered_by_mac=mac_ew - active["mac"],
                mac_uncovered_by_ew=mac_ew - active["ew"],
                dmai_uncovered=span_union(spans["dmai"]+spans["mac"]+spans["ew"]) - mac_ew,
                mac_dmai_overlap=active["mac"]+active["dmai"]-span_union(spans["mac"]+spans["dmai"]),
                dmai_alone=combined-span_union([item for engine,v in spans.items() if engine!="dmai" for item in v]),
                dmao_uncovered=span_union(spans["dmao"]+spans["mac"]+spans["ew"]) - mac_ew,
                issued_uncovered=combined - mac_ew,
                ema_only=mac_ew,
                no_engine=max(0.0, launch["dur"] - combined),
                mac_intervals=len(spans["mac"]), ew_intervals=len(spans["ew"]),
                ds_intervals=len(spans["ds"]),
            ))
        if rounds:
            medians = {field: median(row[field] for row in rounds) for field in rounds[0] if field != "index"}
            sampled_units[unit] = dict(rounds=len(rounds), medians=medians, samples=rounds)
    assert 0 in sampled_units and sampled_units[0]["rounds"] >= 4, (name, counts)
    result[name] = dict(launches=len(launches), traced_units=sampled_units, marker_us=marker["dur"])
    unit0 = sampled_units[0]
    print(name, unit0["rounds"], {k: round(v, 3) for k, v in unit0["medians"].items()}, "units", sorted(sampled_units))
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
