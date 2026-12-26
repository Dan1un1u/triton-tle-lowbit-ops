"""Validate the real-input gain sweep and an independent CPU cast control.

Timings cover the graph-replayed K640 launch alone, including SRAM conversion.
Accuracy includes the actual repair plan and BF16 writeback. CPU scores use
the identical captured operands and the same repaired rows, not device latency.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from qa_summary import validate, TASKS

TARGETS = ("127", "160", "192", "254")
ARMS = ("zero", *TARGETS)
VALUES = 8192 * 32 * 128


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def cast_rows(folder, domain):
    logs = sorted(folder.glob(domain + "-*-of-*.json"))
    rows, sources = {}, {}
    assert logs
    for rank in range(len(logs)):
        file = folder / f"{domain}-{rank}-of-{len(logs)}.json"
        record = read(file)
        assert record["rank"] == rank and record["workers"] == len(logs)
        assert record["input"] == "qa-audit-" + domain
        assert record["reference"] == digest(folder / "pv_mixed_reference.py")
        assert record["basis"] == ["before", "after", "rounding", "interaction"]
        assert record["levels"] == list(map(int, TARGETS))
        assert list(map(int, record["rows"])) == list(range(96 + rank, 192, len(logs)))
        rows.update(record["rows"])
        sources[file.name] = digest(file)
    assert sorted(map(int, rows)) == list(range(96, 192))
    return rows, sources


def combine(rows, control):
    count = len(rows)
    assert count
    power = sum(r["power"] for r in rows)
    timings = {arm: sum(r["timing"][arm]["ms"] for r in rows) for arm in ARMS}
    result = dict(layers=count, checked=count * VALUES,
                  active=sum(r["arms"]["127"]["error"] > 0 for r in rows),
                  repairs=sum(r["zero"]["tiles"] for r in rows),
                  power=power, k640_ms=timings, levels={})
    for target in TARGETS:
        errors = [r["arms"][target]["error"] for r in rows]
        before = [r["arms"]["127"]["error"] for r in rows]
        l2 = [math.sqrt(e / r["power"]) for e, r in zip(errors, rows)]
        ms = [r["timing"]["127"]["ms"] - r["timing"][target]["ms"] for r in rows]
        entry = dict(l2=math.sqrt(sum(errors) / power), peak=max(l2),
                     over=sum(x >= .01 for x in l2), better=sum(x < y for x, y in zip(errors, before)),
                     worse=sum(x > y for x, y in zip(errors, before)),
                     median_us_saved=1000. * median(ms))
        if control:
            e, b, h, cross = [sum(u) for u in zip(*(r["cpu"]["scores"][target] for r in rows))]
            f32 = sum(r["cpu"]["before"] for r in rows)
            bf = sum(r["cpu"]["after"] for r in rows)
            assert math.isclose(e+h+cross, b, abs_tol=1e-15, rel_tol=1e-8)
            # Ratios of energies; the cross term is signed.
            entry.update(cpu_f32=math.sqrt(e / f32), cpu_bf16=math.sqrt(b / bf),
                         rounding_energy=h / bf, interaction=cross / bf,
                         max_abs_cpu_delta=max(abs(x - math.sqrt(r["cpu"]["scores"][target][1] /
                                                                 r["cpu"]["after"]))
                                               for x, r in zip(l2, rows)))
        result["levels"][target] = entry
    return result


def report(path, spot, cast):
    meta = read(spot / "untimed.json")
    raw = spot / "run/results/spot.json"
    runs = validate(raw, meta["binary"], meta["board"])
    result = dict(spot_source=digest(raw), domains={}, raw={}, records={})
    if cast:
        result.update(cpu_reference=digest(cast / "pv_mixed_reference.py"),
                      cpu_observer=digest(cast / "pv_components.py"))
    combined = []
    seen = set()
    for name in sorted(TASKS):
        qa = spot / ("qa-" + name + ".json")
        src = path / ("paired-" + name + ".json")
        audit, data = read(qa), read(src)
        assert audit["series"] == name and audit["k640"] == meta["binary"]
        assert data["source"] == "p800_history_640_depth3"
        # The device performing the paired replay may differ from the capture device.
        assert data["board"] == result.setdefault("board", data["board"])
        assert data["symbols"] == result.setdefault("symbols", data["symbols"])
        assert data["symbols"]["127"] == meta["binary"]
        assert set(data["symbols"]) == set(TARGETS) and len(set(data["symbols"].values())) == 4
        assert sorted(map(int, data["rows"])) == list(range(96, 192))
        info = dict(input_hash=next(x["input_hash"] for x in runs if x["domain"] == name),
                    audit=digest(qa), sweep=digest(src))
        if cast:
            cpu, info["cpu"] = cast_rows(cast, name)
        for idx, r in data["rows"].items():
            a = audit["rows"][idx]
            assert r["before_after"] and r["source"] == a["source"] and r["source"] not in seen
            seen.add(r["source"])
            assert 0 < r["power"] < math.inf and a["checked_values"] == VALUES
            assert r["arms"]["127"]["vs_capture"] == 0
            assert set(r["timing"]) == set(ARMS) and set(r["arms"]) == set(TARGETS)
            order = int(idx) % len(ARMS)
            assert list(r["timing"]) == list(ARMS[order:] + ARMS[:order])
            for tag in ARMS:
                x = r["zero"] if tag == "zero" else r["arms"][tag]
                assert x["invalid"] == [0, 0, 0] and x["zeros"] == 0
                assert len(x["marks"]) == 6 and x["marks"][2:4] == r["zero"]["marks"][2:4]
                assert x["tiles"] == r["zero"]["tiles"]
                t = r["timing"][tag]
                assert len(t["samples_ms"]) == 9 and t["ms"] == median(t["samples_ms"])
                assert all(0 < val < math.inf for val in t["samples_ms"])
                if tag != "zero":
                    assert 0 <= x["error"] < math.inf
                    if a["fraction_after_repairs"] == 0:
                        assert x["error"] == 0
            if cast:
                c = cpu[idx]
                assert c["source"] == r["source"] and c["checked"] == VALUES
                assert set(c["scores"]) == set(TARGETS)
                assert abs(c["algorithm_l2"] - a["algorithm_l2"]) < 1.e-6
                r["cpu"] = c
        # The harness warms up real slots 144 and 191 first. Use slot number,
        # not JSON insertion order, to distinguish 24K from 32K.
        segment = [data["rows"][str(i)] for i in range(96, 192)]
        # Keep aggregate energies, medians and anonymized digests only.
        # The nine samples are sufficient to recheck timing statistics.
        records = []
        for index, r in enumerate(segment, start=96):
            item = dict(index=index, source=r["source"], power=r["power"],
                        timing=r["timing"], zero={"tiles":r["zero"]["tiles"]},
                        arms={t: {"error":r["arms"][t]["error"]} for t in TARGETS})
            if cast:
                item["cpu"]={k:r["cpu"][k] for k in ("before","after","scores")}
            records.append(item)
        result["records"][name] = records
        result["raw"][name] = info
        result["domains"][name] = combine(segment, bool(cast))
        combined.extend(segment)
    assert len(seen) == 288
    result["all"] = combine(combined, bool(cast))
    result["per_context"] = {str(ctx): combine([v for i, v in enumerate(combined)
                                  if (i % 96) // 48 == j], bool(cast))
                             for j, ctx in enumerate((24576, 32768))}
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("spot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cast", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    trial = report(args.path, args.spot, args.cast)
    print("ms", trial["all"]["k640_ms"])
    for key, row in trial["all"]["levels"].items():
        print(key, row["l2"], row["peak"], row["over"], row.get("cpu_f32"))
    args.out.write_bytes((json.dumps(trial, allow_nan=False, separators=(",", ":")) + "\n").encode())
