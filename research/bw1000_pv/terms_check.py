"""Reproduce the fixed order statistics used to diagnose PV-only errors."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from locate import METRICS, ROOT, SIZES, archived, read, select


def plan(grid):
    cases = {}
    for n in SIZES:
        # Nearest ranks, with a stable tie break. No answer or timings enter.
        rows = sorted(
            select(grid, keys=n), key=lambda z: (z["pv_only_l2"], z["shard"], z["index"], z["layer"])
        )
        assert len(rows) == 384 * 48
        for rank, label in [
            (len(rows) // 2 - 1, "median"),
            (math.ceil(0.99 * len(rows)) - 1, "p99"),
            (-3, "third"),
            (-2, "second"),
            (-1, "max"),
        ]:
            row = rows[rank]
            cases[row["shard"], row["index"], n, row["layer"]] = label, row
    assert len(cases) == 20
    return cases


def sanitize(path):
    m = read(path)
    assert m["arm"] == "1099_error_terms" and m["variant"] == 1099 and m["natural"] and m["complete"]
    assert (
        m["graph_mode"] == "FULL_DECODE_ONLY" and m["pages"] == 520 and m["sampling"] == [0, 0, 128, True]
    )
    assert (m["input_tokens"], m["output_tokens"], m["chunk"]) == (32768, 128, 8192)
    assert m["dispatch"]["visible_devices"] == 1 and all(
        m["coverage"][str(n)] == {str(l): 256 for l in range(48)} for n in SIZES
    )
    assert all(
        m["capture"][k] == 48 for k in ("matrix_key_decode", "matrix_value_decode", "packed_k_decode")
    )
    proof = m["tested"]
    assert proof["proof"]["binary"] == m["binary"] and proof["proof"]["stage"] == m["stage"]
    assert int(proof["pci"][5:7], 16) == m["dispatch"]["pci_bus_id"]
    data = {k: m[k] for k in ("source", "stage", "binary", "probe", "case_set", "samples")}
    for row in data["samples"]:
        assert set(row) == {
            "shard",
            "index",
            "domain",
            "input_hash",
            "output_hash",
            "calls",
            "graphs",
            "forced",
            "checked",
        }
    return dict(
        **data,
        board=m["dispatch"]["pci_bus_id"],
        image=proof["image"],
        op=proof["proof"]["sha256"],
        digest=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def analyze(data, grid):
    todo = plan(grid)
    requests = {(r["shard"], r["index"]): r for p in grid["parts"] for r in p["requests"]}
    assert all(data[k] == grid["parts"][0][k] for k in ("source", "stage", "binary", "case_set", "image"))
    assert set(data["probe"]) == {
        "terms.py",
        "front_error.py",
        "sensitive.py",
        "repair_math.py",
        "grid.py",
        "runner.py",
    }
    rows = {}
    prompts = set()
    for sample in data["samples"]:
        key = sample["shard"], sample["index"]
        assert key not in prompts and sample["checked"]
        prompts.add(key)
        actual = requests[key]
        assert all(
            sample[k] == actual[k]
            for k in ("domain", "input_hash", "output_hash", "calls", "graphs", "forced")
        )
        for term in sample["checked"]:
            n = term["keys"]
            loc = (*key, n, term["layer"])
            label, item = todo.pop(loc)
            audit = term["verification"]
            assert (term["lead"], term["headroom"], term["guard"]) == (
                (2048, 1.25, 4) if n == 8192 else (0, 1.0, 64)
            )
            assert (
                audit["elements"] == term["elements"] == 33554432 and audit["waves"] == item["waves"] == 0
            )
            assert audit["shifts"] == item["shifts"]
            assert all(abs(audit[k] - item[k]) < 1.0e-8 for k in METRICS)
            projected = term["projection"]
            assert (
                set(projected) == {"round", "edge", "P", "clip"}
                and abs(sum(projected.values()) - 1) < 1.0e-5
            )
            delta = term["incremental_l2"]
            assert all(math.isfinite(x) and x >= 0 for x in delta.values())
            gap = abs(delta["all"] - item["pv_only_l2"])
            assert gap < 1.0e-5
            rows.setdefault(str(n), {})[label] = dict(
                where=list(loc),
                pv_only_l2=item["pv_only_l2"],
                l2=delta,
                projection=projected,
                closure_gap=gap,
            )
    assert not todo
    return dict(tensors=20, prompts=len(prompts), cells=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", action="store_true")
    p.add_argument("--raw", type=Path)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    grid = archived()
    if args.cases:
        print(" ".join(":".join(map(str, k)) for k in plan(grid)))
        return
    data = sanitize(args.raw) if args.raw else read(ROOT / "terms-1099.json")
    answer = analyze(data, grid)
    if args.save:
        with args.save.open("x", encoding="utf8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
