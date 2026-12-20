"""Preserve both the pre-timing C8 assertion failure and the instrumented retry.

Only aggregate CPU checks are exported. Neither activations nor model outputs are saved.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from pathlib import Path

import policy_audit as policy

TARGET = policy.TARGET.with_name("gate.json")


def collect(outer: Path):
    lines_top = outer.read_text(encoding="utf8", errors="replace").splitlines()
    p = Path(next(v.split()[1] for v in lines_top if v.startswith("PAIRED ")))
    t = outer.with_suffix(".status")
    cfg = json.load((p / "c8-result.json").open())
    lines = (p / "worker.log").read_text(errors="replace").splitlines()
    m = cfg["pv"]
    a = {
        "board": cfg["physical_board"],
        "dies": cfg["physical_devices"],
        "graph": cfg["config"]["graph"],
        "input_sha": cfg["config"]["input_token_sha256"],
        "worker_sha": hashlib.sha256(
            (p.parent.parent / "w8a8-input" / "gate_half_vllm_overlay.py").read_bytes()
        ).hexdigest(),
        "digests": m["depth_policy"]["digests"],
        "loaded": [
            [w["rank"], len(w["hits"]), max(v["l2"] for v in w["checks"])]
            for w in cfg["pv_shadow"]
        ],
        "order": [],
        "asserts": [],
        "checks": [],
        "samples": len(cfg["samples"]),
        "exit": int(t.read_text().strip()),
        "sha256": hashlib.sha256((p / "c8-result.json").read_bytes()).hexdigest(),
    }
    if any("PV_GATE_PROOF " in l for l in lines_top):
        a["trace"] = []
        a["stage"] = next(
            json.loads(l.split("PV_GATE_PROOF ")[1])
            for l in lines_top
            if "PV_GATE_PROOF " in l
        )
    arm = None
    for l in lines:
        if "FLAGOS_E2E_REQUEST c8_combined pv-" in l:
            arm = l.split("FLAGOS_E2E_REQUEST c8_combined pv-")[1].split()[0]
            a["order"].append(arm)
        if "PV_CPU_RESIDUAL " in l:
            a["trace"].append(
                dict(arm=arm, **json.loads(l.split("PV_CPU_RESIDUAL ")[1]))
            )
        if "PV_GATE_CHECK " in l:
            row = l.split("PV_GATE_CHECK ")[1].split()
            if len(row) == 7:
                a["checks"].append(
                    {
                        "arm": arm,
                        "rank": int(row[0]),
                        "layer": int(row[1]),
                        "output": float(row[2]),
                        "preactivation": float(row[3]),
                        "fixpipe_order": float(row[4]),
                        "scale_mismatch": float(row[5]),
                        "projection": float(row[6]),
                    }
                )
        if "AssertionError: (" in l:
            msg = l.split("AssertionError: ")[1].split(")")[0] + ")"
            if (
                re.fullmatch(r"\([01], [0-9]{1,2}, [0-9.]+\)", msg)
                and msg not in a["asserts"]
            ):
                a["asserts"].append(msg)
    for k, v in cfg.get("full_tail_reference", {}).items():
        if isinstance(v, list) and v:
            a[k + "_full"] = [
                [w["rank"], x["layer"], x["rows"], x["relative_l2"]]
                for w in v
                for x in w["full_checks"]
            ]
    return a


def tag(x):
    return x["arm"], x["rank"], x["layer"]


def review(results, run):
    meta = policy.read(policy.BASE / "evidence" / "run.json")
    failed, completed = results["interrupted"], results["completed"]
    digests = policy.plan()["digests"]
    assert completed["sha256"] == run["digests"][1]
    stage = completed["stage"]
    assert (
        stage["before"] == failed["worker_sha"]
        and stage["after"] == completed["worker_sha"]
    )
    assert stage["driver"] == policy.sha(policy.BASE / "policy_detail.py")
    for record in (failed, completed):
        assert record["board"] == meta["board"] and record["dies"] == meta["dies"]
        assert (
            record["graph"] == meta["graph"]
            and record["input_sha"] == meta["input_sha256"]
        )
        assert record["digests"] == digests and re.fullmatch(
            r"[a-f0-9]{64}", record["sha256"]
        )
        assert sorted((r, n) for r, n, _ in record["loaded"]) == [(0, 144), (1, 144)]
        assert all(0 <= ratio < 0.01 for _, _, ratio in record["loaded"])
        assert all(
            x["scale_mismatch"] == 0 and x["projection"] == 0 for x in record["checks"]
        )
        modes = ["frozen"] if record is failed else list(policy.LABELS)
        expect = {
            (arm + "-audit", r, l) for arm in modes for r in (0, 1) for l in (0, 2, 47)
        }
        assert (
            len(record["checks"]) == len(expect)
            and {tag(x) for x in record["checks"]} == expect
        )
    assert (
        failed["exit"] != 0
        and failed["samples"] == 0
        and failed["order"] == ["shadow", "frozen-audit"]
    )
    assert "trace" not in failed and len(failed["asserts"]) == 1
    bad = [v for v in failed["checks"] if v["fixpipe_order"] >= 0.01]
    assert len(bad) == 1 and (
        bad[0]["rank"],
        bad[0]["layer"],
        bad[0]["fixpipe_order"],
    ) == ast.literal_eval(failed["asserts"][0])
    assert (
        completed["exit"] == 0
        and not completed["asserts"]
        and completed["samples"] == len(run["samples"]) == 16
    )
    stages = ["shadow"] + [name + "-audit" for name in policy.LABELS]
    for key in ("warmups", "samples"):
        for i, row in enumerate(run[key]):
            assert list(row) == [policy.LABELS[name] for name in policy.ORDERS[i % 4]]
            stages.extend(f"{name}-{key}-{i}" for name in policy.ORDERS[i % 4])
    assert completed["order"] == stages
    samples = {tag(x): x["fixpipe_order"] for x in completed["checks"]}
    assert all(
        x["output"] < 0.01 and x["fixpipe_order"] < 0.01 and x["preactivation"] < 0.001
        for x in completed["checks"]
    )
    all_rows = {}
    for arm, label in policy.LABELS.items():
        records = completed[arm + "_full"]
        assert sorted((r, l, n) for r, l, n, _ in records) == [
            (r, l, 262144) for r in (0, 1) for l in (0, 47)
        ]
        assert all(0 <= v < 0.01 for _, _, _, v in records)
        all_rows.update({(arm + "-audit", r, l): v for r, l, _, v in records})
        assert max(v for _, _, _, v in records) == run["gates"][label]["full_checks"]
        assert (
            max(v for (a, r, l), v in samples.items() if a == arm + "-audit")
            == run["gates"][label]["checks"]
        )

    def subset(name):
        return [x for x in completed["trace"] if x["kind"] == name]

    assert len(completed["trace"]) == len(samples) + len(all_rows)
    for name, n, source in [
        ("sample_fixpipe", 12, samples),
        ("full_silu", 262144, all_rows),
    ]:
        measured = subset(name)
        assert len(measured) == len(source) and {tag(x) for x in measured} == set(
            source
        )
        for x in measured:
            assert (x["groups"], x["partial_rows"]) == divmod(n, 12)
            assert x["rows"] == n and x["total_ref"] > 0
            assert math.isclose(
                math.sqrt(x["total_error"] / x["total_ref"]), x["l2"], rel_tol=1.0e-10
            )
            assert math.isclose(x["l2"], source[tag(x)], abs_tol=1.0e-8)
            assert 0 <= x["over"] <= x["groups"] and 0 <= x["p99"] <= x["worst"]
            assert (x["worst"] >= 0.01) == bool(x["over"])
            assert (
                0 <= x["max_code"] <= 1 and x["more"] == 0 and 0 <= x["one"] <= 384 * n
            )
            assert 0 <= x["rows_changed_scale"] <= n
            a, b = x["codes_at_ref_scale"], x["scale_at_device_codes"]
            assert abs(a - b) - 1.0e-6 <= x["l2"] <= a + b + 1.0e-6

    def span(rows, key):
        return [f(t[key] for t in rows) for f in (min, max)]

    def stats(layer):
        rows = [t for t in subset("full_silu") if t["layer"] == layer]
        return {
            k: span(rows, k)
            for k in (
                "l2",
                "codes_at_ref_scale",
                "scale_at_device_codes",
                "over",
                "p99",
                "worst",
                "max_code",
                "groups",
            )
        } | {
            "sample_fixpipe": span(
                [t for t in subset("sample_fixpipe") if t["layer"] == layer], "l2"
            ),
            "n": len(rows),
        }

    return {"interrupted": bad[0], "layer0": stats(0), "layer47": stats(47)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs=2, type=Path, metavar=("FAILED_LOG", "RETRY_LOG"))
    p.add_argument("--file", type=Path, default=TARGET)
    p.add_argument("--timing", type=Path, default=policy.TARGET)
    args = p.parse_args()
    timing = policy.read(args.timing)
    if args.collect:
        data = dict(
            zip(("interrupted", "completed"), map(collect, args.collect), strict=True)
        )
        review(data, timing)
        with args.file.open("x", encoding="utf8", newline="\n") as file:
            file.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(review(policy.read(args.file), timing), indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all checks")
    main()
