"""Extract aggregate diagnostics. Keep failures separate from completed timings."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from gate_patch import OBJECTS, PINS

STOCK = "2d75f392c9b554ed8e4f0c65255ef68b7fd740c87087dfbf615094bfa0c4c9a4"


def failed(result):
    doc = json.loads(result.read_bytes())
    assert not doc["completed"] and not doc["samples"]
    path = result.with_name("worker.log")
    log = path.read_text(errors="replace")
    requests = re.findall(r"FLAGOS_E2E_REQUEST c8_combined (pv-[\w-]+)", log)
    assert requests and "-audit" in requests[-1] and "AssertionError:" in log
    rows = []
    for line in log.splitlines():
        if "PV_GATE_CHECK " not in line:
            continue
        row = line.split("PV_GATE_CHECK ", 1)[1].split()
        if len(row) != 7 or not all(re.fullmatch(r"[0-9.eE+-]+", x) for x in row):
            continue
        i, layer = map(int, row[:2])
        legacy, hidden, fixpipe, delta, projection = map(float, row[2:])
        if max(legacy, fixpipe) >= 0.01 or hidden >= 0.001:
            rows.append(
                dict(
                    rank=i,
                    layer=layer,
                    legacy=legacy,
                    preactivation=hidden,
                    exact=fixpipe,
                    scale_delta=delta,
                    projection=projection,
                )
            )
    assert rows
    return dict(
        board=doc["physical_board"],
        failed_at=requests[-1],
        failures=rows,
        completed=False,
        measured=0,
        source=sha256(result.read_bytes()).hexdigest(),
        log=sha256(path.read_bytes()).hexdigest(),
    )


def check(rows):
    assert len(rows) == 24
    counts = {key: 0 for key in [(i, m) for i in range(2) for m in ("guard", "orbit8")]}
    pins = dict(stock=STOCK, **OBJECTS)
    for x in rows:
        assert x["layer"] == 47 and x["n"] == 262144 and 2 <= x["selected"] <= 12
        counts[(x["rank"], x["mode"])] += 1
        assert {k: z["object"] for k, z in x["arms"].items()} == pins
        for z in x["arms"].values():
            assert 0 <= z["full"] and 0 < z["us"]
            assert 0 <= z["code_gap_gt_one"] <= z["codes"] <= x["n"] * 384
    assert set(counts.values()) == {6}
    return {
        k: dict(
            median_us=median(x["arms"][k]["us"] for x in rows),
            max_full=max(x["arms"][k]["full"] for x in rows),
            max_sample=max(x["arms"][k]["exact"] for x in rows),
            median_sample=median(x["arms"][k]["exact"] for x in rows),
            sample_failures=sum(x["arms"][k]["exact"] >= 0.01 for x in rows),
            legacy_failures=sum(x["arms"][k]["legacy"] >= 0.01 for x in rows),
            total_rows=sum(x["n"] for x in rows),
            bad_rows=sum(x["arms"][k]["row_ge_1pct"] for x in rows),
            different_codes=sum(x["arms"][k]["codes"] for x in rows),
            larger_diff=sum(x["arms"][k]["code_gap_gt_one"] for x in rows),
        )
        for k in pins
    }


def audit(result):
    doc = json.loads(result.read_bytes())
    assert doc["completed"] and not doc["samples"] and not doc["warmups"]
    cfg = doc["pv"]["arithmetic_probe"]
    assert cfg["objects"] == OBJECTS and cfg["sources"] == PINS
    order = [
        mode
        for i in range(6)
        for mode in (("orbit8", "guard") if i % 2 == 0 else ("guard", "orbit8"))
    ]
    rows = []
    for i, worker in enumerate(doc["gate_audit"]):
        assert i == worker["rank"]
        assert [z["mode"] for z in worker["items"]] == order
        assert all(z["rank"] == i for z in worker["items"])
        rows += worker["items"]
    return dict(
        board=doc["physical_board"],
        summary=check(rows),
        records=rows,
        probe=cfg,
        source=sha256(result.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--aborted", type=Path, nargs="+")
    ap.add_argument("--save", type=Path, required=True)
    opts = ap.parse_args()
    assert opts.input or opts.aborted
    report = audit(opts.input) if opts.input else {}
    if opts.aborted:
        report["aborted"] = [failed(p) for p in opts.aborted]
    opts.save.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
