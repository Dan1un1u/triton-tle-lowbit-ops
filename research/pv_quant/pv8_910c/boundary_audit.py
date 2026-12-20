"""Audit all-layer update-to-output graph timings and their paired C8 references."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from matched_fast import ABI, D3_CENTER, D6_CENTER, PINS, SWEEP
from mixed_depth import plan

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "diagnostics" / "boundary"
INPUTS = ("archive", "articles", "incident", "peak")
MODES = ("s8", "probe", "three", "pv8", "cann")


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkhex(s):
    assert re.fullmatch("[a-f0-9]{64}", s)


def summarize(rows):
    subjects = ("cann", "s8", "probe", "three", "pv8", "mixed")
    count = len(rows)
    measures = {mode: [] for mode in subjects}
    times = {mode: [] for mode in subjects}
    for x in rows:
        for name in subjects:
            chosen = name if name != "mixed" else x["policy"]
            times[name].append(x["times"][chosen])
            if name != "cann":
                measures[name].append(x["measures"][chosen])
    med = {k: [statistics.median(z) for z in v] for k, v in times.items()}
    # A ratio uses every captured tensor once. Do not weight layers by activation energy for latency.
    out = {}
    for k in subjects:
        v = med[k]
        item = {
            "n": count,
            "ms": statistics.median(v),
            "mean_ms": statistics.mean(v),
            "range": [min(v), max(v)],
        }
        for ref in ("s8", "cann", "probe"):
            x = [n / m for n, m in zip(med[ref], v, strict=True)]
            item["vs_" + ref] = {
                "ratio_of_means": statistics.mean(med[ref]) / statistics.mean(v),
                "faster_layers": sum(g > 1 for g in x),
                "min": min(x),
                "max": max(x),
                "faster_rounds": sum(
                    a > b
                    for aa, bb in zip(times[ref], times[k], strict=True)
                    for a, b in zip(aa, bb, strict=True)
                ),
            }
        if k != "cann":
            peak = max(range(count), key=lambda i: measures[k][i]["l2"])
            item.update(
                global_l2=math.sqrt(
                    math.fsum(z["d2"] for z in measures[k])
                    / math.fsum(z["n2"] for z in measures[k])
                ),
                over=sum(z["l2"] >= 0.01 for z in measures[k]),
                worst=measures[k][peak]["l2"],
                worst_loc=[rows[peak]["layer"], rows[peak]["rank"]],
                rejected=sum(z["rejects"] for z in measures[k]),
            )
        out[k] = item
    return {
        "paths": out,
        "equal_qkv": sum(not any(row["qkv_differences"].values()) for row in rows),
        "qkv_max": {
            key: max(row["qkv_differences"][key] for row in rows)
            for key in ("qc", "qs", "k", "v")
        },
        "saved_exact": sum(
            row["saved"] == row["measures"]["s8"]["output"] for row in rows
        ),
        "saved_l2": max(row["frozen_vs_saved"]["l2"] for row in rows),
        "candidate_exact": sum(
            row["model"] == row["measures"][row["used"]]["output"] for row in rows
        ),
    }


def forensic(m, allow_pilot=False):
    meta = read(ROOT / "evidence" / "run.json")
    spec = m["config"]
    rule = plan()
    assert m["completed"] and spec["board"] == meta["board"]
    assert not spec["mid"] and not spec["wide"] and spec["names"] == list(PINS)
    assert spec["binaries"] == PINS and spec["base_worker"] == SWEEP
    assert m["kernels"] == {"s8": meta["binaries"]["c8_s8"], **PINS}
    assert (
        spec["policy"] == rule
        and spec["depth_offsets"] == [D3_CENTER, D6_CENTER]
        and spec["abi"] == ABI
    )
    assert spec["driver"] == digest(ROOT / "boundary.py")
    assert spec["device"] == digest(ROOT / "boundary_device.py")
    checkhex(spec["capture"])
    checkhex(m["input"])
    nl, nt = spec["layers"], spec["rounds"]
    assert (nl, nt) == (48, 20) or (allow_pilot and (nl, nt) == (1, 5))
    rows = m["records"]
    assert [(v["layer"], v["rank"]) for v in rows] == [
        (i, k) for i in range(nl) for k in range(2)
    ]
    assert len({tuple(v["qkv"]) for v in rows}) == len(rows)
    for r in rows:
        assert r["policy"] == (
            "pv8" if r["layer"] in rule["layers"]["32768"] else "three"
        )
        assert r["used"] == (r["policy"] if m["layer_choice"] else "pv8")
        assert set(r["qkv_differences"]) == {"qc", "qs", "k", "v"}
        assert all(type(v) is int and v >= 0 for v in r["qkv_differences"].values())
        assert len(r["qkv"]) == 5
        for h in r["qkv"] + [r["cann"], r["saved"], r["model"]]:
            checkhex(h)
        assert set(r["measures"]) == set(MODES) - {"cann"} and set(r["times"]) == set(
            MODES
        )
        for seq in r["times"].values():
            assert len(seq) == nt and all(0 < t < 1000 for t in seq)
        for v in list(r["measures"].values()) + [r["frozen_vs_saved"]]:
            assert (
                math.isfinite(v["n2"])
                and v["n2"] > 0
                and math.isfinite(v["d2"])
                and v["d2"] >= 0
            )
            assert math.isclose(math.sqrt(v["d2"] / v["n2"]), v["l2"], rel_tol=1e-10)
        s8 = r["measures"]["s8"]
        assert s8["l2"] == 0
        for v in r["measures"].values():
            checkhex(v["output"])
            checkhex(v["flags"])
            assert v["n2"] == s8["n2"] and 0 <= v["rejects"] <= 1024
        if not any(r["qkv_differences"].values()):
            assert r["saved"] == s8["output"] and r["frozen_vs_saved"]["l2"] == 0
            assert r["model"] == r["measures"][r["used"]]["output"]
    return summarize(rows)


def ingest(panel, live):
    x = read(panel)
    m = read(live)
    assert digest(live) == x["config"]["capture"]
    assert m["shadow_only"] and m["pv"]["all_q"] and m["pv"]["raw"]
    assert m["physical_board"] == x["config"]["board"]
    x["input"] = m["config"]["input_token_sha256"]
    selection = m["pv"].get("depth_policy")
    if selection is not None:
        assert selection == plan()
    x["layer_choice"] = selection is not None
    t = {
        (v["layer"], w["rank"]): v
        for w in m["pv_shadow"]
        for v in w["checks"]
        if v["context"] == 32768
    }
    assert len(t) == 96
    for r in x["records"]:
        v = t[r["layer"], r["rank"]]
        assert r["saved"] == v["frozen_output_sha256"]
        r["model"] = v["candidate_output_sha256"]
        r["used"] = r["policy"] if x["layer_choice"] else "pv8"
    return x


def validate_source(k, d):
    pins = {
        "archive": "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432",
        "incident": "c644d657adf4c9125bea30af1c74ad7b862fe09478924176eb5cdbf95b269906",
        "articles": "4f1c0f5efdb95ad57c0fd54b853bf18b025d175384b81ef742b921714bb4511f",
        "peak": "d457840fd70bdc6f01c05f0eae81b6c02c6ac5f2021399348a73c70784c412c9",
    }
    assert d["input"] == pins[k] and d["layer_choice"] is (k == "archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument(
        "--build", type=Path, nargs=2, metavar=("GRAPH_JSON", "LIVE_JSON")
    )
    parser.add_argument("--name", choices=INPUTS)
    a = parser.parse_args()
    out = {}
    combined = []
    if a.build:
        if not a.name:
            parser.error("--build needs --name")
        d = ingest(*a.build)
        validate_source(a.name, d)
        forensic(d)
        a.root.mkdir(parents=True, exist_ok=True)
        with (a.root / (a.name + ".json")).open(
            "x", encoding="utf8", newline="\n"
        ) as f:
            f.write(json.dumps(d, allow_nan=False, indent=2) + "\n")
    for k in [a.name] if a.name else INPUTS:
        d = read(a.root / (k + ".json"))
        validate_source(k, d)
        out[k] = forensic(d)
        combined.extend(d["records"])
    if not a.name:
        out["all"] = summarize(combined)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
