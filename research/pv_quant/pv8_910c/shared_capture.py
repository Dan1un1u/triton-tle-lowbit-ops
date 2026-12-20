"""Compare three and six fine-page PV on one unchanged long-text activation capture.

The old and new panels are independently timed. The numerical comparison
has identical inputs. A panel time is neither a paired cross-version latency
nor the full KV-to-output boundary.
"""

import argparse
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from audit import S8, relative
from pack_results import model, read

STAGES = 24576, 32768
KEYS = {
    (rank, layer, ctx) for rank in range(2) for layer in range(48) for ctx in STAGES
}


def key(row):
    return tuple(int(row[k]) for k in ("rank", "layer", "context"))


def both(live, short, long):
    status = model(live)
    assert live["pv"]["capture"] and live["pv"]["all_q"] and live["pv"]["raw"]
    assert short["config"]["panel"] == long["config"]["panel"]
    assert short["sha256"]["pv8"] != long["sha256"]["pv8"]
    assert sum(status["long_binary"] == v["sha256"]["pv8"] for v in (short, long)) == 1
    checks = {
        (worker["rank"], row["layer"], row["context"]): row
        for worker in live["pv_shadow"]
        for row in worker["checks"]
        if row["context"] in STAGES
    }
    assert set(checks) == KEYS
    results = {k: dict(zip(("rank", "layer", "context"), k)) for k in sorted(KEYS)}
    sources = {}
    for label, run in (("d3", short), ("d6", long)):
        cfg = run["config"]
        assert run["completed"] and cfg["export_all"]
        assert not cfg["mid"] and run["sha256"]["s8"] == S8
        assert status["physical_board"] == cfg["board"]
        assert cfg["panel_rounds"] >= 2
        assert (
            len(run["records"]) == len(KEYS) and set(map(key, run["records"])) == KEYS
        )
        sources[label] = {
            "candidate": run["sha256"]["pv8"],
            "runtime": cfg["center_sha256"],
            "rounds": cfg["panel_rounds"],
        }
        if run["sha256"]["pv8"] == status["long_binary"]:
            assert status["center_sha256"] == cfg["center_sha256"]
        for row in run["records"]:
            k = key(row)
            m = row["metrics"]["pv8"]
            assert row["bitwise"] and m["common_fallback_exact"] and m["matched_exact"]
            assert m["route_diff"] == m["matched_diff"] == m["flag_diff"] == 0
            out = results[k]
            if label == "d3":
                out["rejects"] = m["rejects"]
            else:
                assert (
                    m["rejects"] == out["rejects"] and m["sq_norm"] == out["d3_sq_norm"]
                )
            if run["sha256"]["pv8"] == status["long_binary"]:
                assert isclose(m["l2"], checks[k]["l2"], rel_tol=5e-6)
            for field in ("l2", "sq_error", "sq_norm", "p99", "max_row"):
                out[label + "_" + field] = m[field]
            for name in ("s8", "pv8"):
                times = row["panel_ms"][name]
                assert len(times) == cfg["panel_rounds"]
                assert all(isfinite(v) and v > 0 for v in times)
                out[label + "_" + name + "_median_ms"] = median(times)
    meta = {
        "input_sha256": status["input_sha256"],
        "board": status["physical_board"],
        "capture_binary": status["long_binary"],
        "frozen": S8,
        "sources": sources,
    }
    return meta, list(results.values())


def describe(records):
    assert set(map(key, records)) == KEYS and len(records) == len(KEYS)
    summary = {}
    for c in STAGES:
        items = [v for v in records if int(v["context"]) == c]
        assert all(float(v["d3_sq_norm"]) == float(v["d6_sq_norm"]) for v in items)
        summary[c] = {
            "d3": relative(items, "d3_"),
            "d6": relative(items, "d6_"),
            "improved": sum(float(m["d6_l2"]) < float(m["d3_l2"]) for m in items),
            "previous_failures": [
                [int(v["rank"]), int(v["layer"]), float(v["d3_l2"]), float(v["d6_l2"])]
                for v in items
                if float(v["d3_l2"]) >= 0.01
            ],
        }
    return summary


def check(folder):
    meta = read(folder / "source.json")
    assert (
        hashlib.sha256((folder / "cases.csv").read_bytes()).hexdigest() == meta["table"]
    )
    assert meta["frozen"] == S8
    assert meta["sources"]["d3"]["candidate"] != meta["sources"]["d6"]["candidate"]
    assert meta["capture_binary"] in {v["candidate"] for v in meta["sources"].values()}
    with (folder / "cases.csv").open(encoding="utf8", newline="") as file:
        return describe(list(csv.DictReader(file)))


def cpu_cases(folder, raw=None):
    """Link a same-contract PyTorch check to the exact six-page case."""
    meta = read(folder / "source.json")
    oracle = folder / "torch.csv"
    if raw is not None:
        data = read(raw)
        assert len(data) == len(KEYS) and {key(z) for z in data} == KEYS
        with oracle.open("x", encoding="utf8", newline="") as f:
            w = None
            for r in sorted(data, key=key):
                assert r["rows"] == 8192 and r["heads"] == 16
                assert (
                    r["binary"] == meta["sources"]["d6"]["candidate"]
                    and r["route_diff"] == 0
                )
                row = {
                    k: r[k]
                    for k in (
                        "rank",
                        "layer",
                        "context",
                        "binary",
                        "rows",
                        "heads",
                        "fallback_rows",
                    )
                }
                for name in ("contract", "vs_c8", "fixed", "full", "archive_full"):
                    row.update(
                        {
                            name + "_" + k: r[name][k]
                            for k in ("sq_error", "sq_norm", "l2")
                        }
                    )
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    w.writeheader()
                w.writerow(row)
    with oracle.open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    with (folder / "cases.csv").open(encoding="utf8", newline="") as f:
        source = {key(r): r for r in csv.DictReader(f)}
    assert len(data) == len(KEYS) and {key(z) for z in data} == KEYS
    for row in data:
        ref = source[key(row)]
        assert int(row["rows"]) == 8192 and int(row["heads"]) == 16
        assert row["binary"] == meta["sources"]["d6"]["candidate"]
        assert int(row["fallback_rows"]) == int(ref["rejects"]) * 128
        assert isclose(float(row["vs_c8_l2"]), float(ref["d6_l2"]), rel_tol=2e-6)
    out = {
        k: relative(data, k + "_")
        for k in ("contract", "vs_c8", "fixed", "full", "archive_full")
    }
    assert out["contract"]["worst"] < 0.01 and out["vs_c8"]["worst"] < 0.01
    return out


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--build", nargs=3, type=Path, metavar=("LIVE", "D3_PANEL", "D6_PANEL")
    )
    parser.add_argument(
        "--cpu", type=Path, help="Optional verified six-page full_reference output"
    )
    args = parser.parse_args()
    if args.build:
        meta, records = both(*map(read, args.build))
        describe(records)
        args.folder.mkdir(parents=True, exist_ok=False)
        file = args.folder / "cases.csv"
        with file.open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        meta["table"] = hashlib.sha256(file.read_bytes()).hexdigest()
        (args.folder / "source.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    if args.cpu or (args.folder / "torch.csv").is_file():
        print(json.dumps(cpu_cases(args.folder, args.cpu), indent=2, allow_nan=False))
    print(json.dumps(check(args.folder), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
