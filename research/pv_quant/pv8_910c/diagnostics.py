"""Recompute the matched-capture, guard, and scheduling checks from portable files."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import shared_capture
from audit import S8
from pack_results import read

HERE = Path(__file__).resolve().parent
DIAG = HERE / "diagnostics"


def guard(bins):
    event = read(DIAG / "guard" / "event.json")
    tile = event["local"]
    assert (
        tile["flat_tiles"] == [218]
        and tile["row_heads"] == tile["extra_rejected_rows"] == 128
    )
    assert [tile[k] for k in ("rank", "layer", "context")] == [1, 2, 24576]
    for name, arm in event["panels"].items():
        assert (
            arm["binary"] == bins[name]
            and arm["frozen_exact"]
            and arm["common_fallback_exact"]
        )
        proof = arm["proof"]
        assert proof["method"] == "forced_union_v1" and proof["both_match"]
        assert (
            proof["common"] == 20
            and proof["new_only"] == [218]
            and not proof["old_only"]
        )
        for field in ("sq_error", "sq_norm"):
            assert math.isclose(proof[field], tile["candidate_c8"][field], rel_tol=1e-6)
    for k in (
        "candidate_c8",
        "candidate_oracle",
        "c8_wide_score",
        "candidate_wide_score",
    ):
        x = tile[k]
        assert math.isclose(
            x["l2"], math.sqrt(x["sq_error"] / x["sq_norm"]), rel_tol=1e-9
        )
    assert tile["candidate_oracle"]["l2"] < 0.01
    peak = event["proximity"]["near"][0]
    assert (
        peak["tile"] == 218
        and peak["half"] == 0
        and min(peak["max"]) < 52 < max(peak["max"])
    )
    return tile


def schedules(digest):
    with (DIAG / "schedules" / "comparison.csv").open(encoding="utf8", newline="") as f:
        rec = list(csv.DictReader(f))
    assert len(rec) == 2 * (60 + 36 + 36)
    result = {}
    for rank in ("0", "1"):
        reference = None
        for name, rounds in (("D6", 60), ("WF", 36), ("WFU", 36)):
            group = [r for r in rec if r["name"] == name and r["rank"] == rank]
            assert len(group) == rounds and {int(z["round"]) for z in group} == set(
                range(rounds)
            )
            assert len({z["binary"] for z in group}) == 1 and all(
                z["board"] == "6" for z in group
            )
            if name == "D6":
                assert group[0]["binary"] == digest
                reference = group[0]["relative_l2"]
            assert all(
                z["relative_l2"] == reference and float(z["relative_l2"]) < 0.01
                for z in group
            )
            medians = {}
            for arm in ("c8_ms", "pv8_ms"):
                times = [float(z[arm]) for z in group]
                assert all(math.isfinite(v) and v > 0 for v in times)
                medians[arm] = median(times)
            result[name + "/" + rank] = medians
    return result


def matched_fast(report, baseline3, baseline6):
    """Audit both timing boundaries of the rotated five-arm experiment."""
    from audit import paired_interval
    from matched_fast import PINS

    cfg = report["config"]
    assert cfg["board"] == baseline6["board"] == baseline3["board"] == 6
    assert cfg["ranks"] == [0, 1] and cfg["names"] == list(PINS)
    assert report["completed"] and cfg["rounds"] == 60
    assert report["sha256"] == {"s8": S8, **PINS}
    assert set(report["ranks"]) == {"0", "1"}
    assert cfg["ready"] and cfg["vendor"] and not cfg["mid"]
    assert not cfg["wide"] and not cfg["profile"]
    expected = {"s8", *PINS}
    by_rank = {}
    for rank, r in report["ranks"].items():
        old = next(i for i in baseline6["historical"] if i["rank"] == int(rank))
        assert old["candidate"] == PINS["probe"] and old["die"] == 12
        l2 = {"s8": 0.0, "probe": old["l2"]}
        for name, meta in (("three", baseline3), ("pv8", baseline6)):
            case = next(
                i
                for i in meta["op"]
                if i["rank"] == int(rank) and i["context"] == 32768
            )
            assert case["qkv_sha256"] == r["sha256"]
            assert meta["binaries"]["pv8_32"] == PINS[name]
            l2[name] = case["l2_c8"]
        assert set(r["stats"]) == expected
        assert len({row["output_sha"] for row in r["stats"].values()}) == 4
        err = {}
        for name, row in r["stats"].items():
            assert row["repeat"] and row["update_exact"] and not row["rejects"]
            assert row["sq_norm"] == r["stats"]["s8"]["sq_norm"] > 0
            y = math.sqrt(row["sq_error"] / row["sq_norm"])
            assert math.isclose(y, row["l2"], rel_tol=1e-9)
            assert math.isclose(y, l2[name], rel_tol=2e-6), (name, y, l2[name])
            assert row["ms"] == median(r["times"][name])
            err[name] = y
        group = {"l2": err}
        for boundary in ("times", "ready"):
            t = r[boundary]
            assert set(t) == expected | {"cann"}
            for x in t.values():
                assert len(x) == 60 and all(math.isfinite(v) and v > 0 for v in x)
            group[boundary] = {
                "median_ms": {name: median(x) for name, x in t.items()},
                "compared_to": {
                    name: {
                        "speedup": median(v) / median(t["pv8"]),
                        "paired_95_ms": paired_interval(v, t["pv8"]),
                        "paired_ms": median(a - b for a, b in zip(v, t["pv8"])),
                        "wins": sum(a > b for a, b in zip(v, t["pv8"])),
                    }
                    for name, v in t.items()
                    if name != "pv8"
                },
            }
        by_rank[rank] = group
    return by_rank


def verify_plan(design):
    """Reverse the documented shadow-only insertions and verify every old file.

    Ranges are inclusive, 1-based in the archived instrumented source. A
    mismatch in either the new or original source invalidates this check.
    The pre-insertion files can also be retrieved from Git commit ce79764.
    """
    insertions = {
        "live.py": (
            "67c4ea6a74be158338f6767a2b40d00155a59ece70b5aa5ef7995dee07764eb6",
            [(194, 197)],
        ),
        "live_probe.py": (
            "3b1ab2e778979e49b85bb504c092a1285eee5a10e43bbe665ea928eceb0385df",
            [(97, 156), (235, 239), (273, 274)],
        ),
    }
    assert len(design["source_sha256"]) == 13
    for file, sha in design["source_sha256"].items():
        data = (HERE / file).read_bytes()
        if file in insertions:
            digest, spans = insertions[file]
            assert hashlib.sha256(data).hexdigest() == digest, file
            lines = data.splitlines(keepends=True)
            for start, end in reversed(spans):
                del lines[start - 1 : end]
            data = b"".join(lines)
        assert hashlib.sha256(data).hexdigest() == sha, file


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    design = read(DIAG / "plan.json")
    verify_plan(design)
    summaries = {}
    bins = {}
    for name in ("incident", "articles", "peak"):
        folder = DIAG / name
        src = read(folder / "source.json")
        assert src["frozen"] == S8 and src["board"] == 6
        for k in ("3", "6"):
            binary = src["sources"]["d" + k]["candidate"]
            assert bins.setdefault(k, binary) == binary
        summaries[name] = shared_capture.check(folder)
        for row in summaries[name].values():
            assert row["improved"] == row["d6"]["below"] == 96
    summaries["incident_cpu"] = shared_capture.cpu_cases(DIAG / "incident")
    summaries["peak_cpu"] = shared_capture.cpu_cases(DIAG / "peak")
    for k, folder in (("3", "evidence_3"), ("6", "evidence")):
        meta = read(HERE / folder / "run.json")
        assert meta["binaries"]["pv8_32"] == bins[k]
    print(
        json.dumps(
            {
                "captures": summaries,
                "same_run": matched_fast(
                    read(DIAG / "matched.json"),
                    read(HERE / "evidence_3" / "run.json"),
                    read(HERE / "evidence" / "run.json"),
                ),
                "guard": guard(bins),
                "schedules": schedules(bins["6"]),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
