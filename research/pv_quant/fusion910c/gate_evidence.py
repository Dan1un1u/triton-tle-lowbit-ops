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


def check_policy(doc, cfg):
    """Validate each allowed departure from the recorded division policy."""
    from reserved import DIVISION

    base = dict(cfg)
    if "verified_host" in doc["pv"]:
        import bridge

        bridge.check_report(doc)
        assert base.pop("binding") == bridge.PINS
    if "mass_limits" in doc["pv"]:
        from upper_mass import prior_signature

        base = prior_signature(base, doc["pv"]["mass_limits"])
    if base.get("orbit") != [15, 32, 34, 36]:
        from risk_map import TAIL9

        assert base["orbit"] == TAIL9
        if "reduction" in base:
            assert "verified_host" in doc["pv"] and bridge.tag(cfg) == bridge.BOUND9
        base = dict(base, orbit=[15, 32, 34, 36])
    if "reduction" in base:
        reduction = base.pop("reduction")
        assert reduction[0] == "scaled" and not reduction[-1]
    assert (
        sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:16] == DIVISION
    )


def completed_controls(sources, division=False):
    from check_results import PLAN
    from quality_matrix import signature

    results = {}
    for path in sources:
        raw = path.read_bytes()
        doc = json.loads(raw)
        assert doc["completed"] and len(doc["samples"]) == 24
        cfg = signature(doc)
        sig = sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
        if division:
            from score import check_cfg
            from gate_live import proof

            check_cfg(doc, doc["physical_board"])
            check_policy(doc, cfg)
            expected = proof(doc["pv"]["gate_math"])
            assert len(doc["free_output"]) == 6
            for trial in doc["samples"] + doc["free_output"]:
                for mode in trial["order"]:
                    workers = trial[mode]["pv_workers"]
                    assert [x["rank"] for x in workers] == [0, 1]
                    assert all(
                        x["arithmetic"] == expected and x["mode"] == mode
                        for x in workers
                    )
        else:
            assert sig == PLAN
        key = sha256(raw).hexdigest()
        assert key not in results
        report = results[key] = dict(
            board=doc["physical_board"], signature=sig, arms={}
        )
        for tag, workers in doc["full_tail_reference"].items():
            assert sorted(z["rank"] for z in workers) == [0, 1]
            assert all(
                z["prefill_candidate"] and z["zero_rows"] == 32 and z["fused"]
                for z in workers
            )
            for worker in workers:
                assert sorted(x["layer"] for x in worker["full_checks"]) == [0, 47]
                assert sorted(x["layer"] for x in worker["checks"]) == [0, 2, 47]
            whole = [x for z in workers for x in z["full_checks"]]
            rows = [x for z in workers for x in z["checks"]]
            assert all(
                x["rows"] == 262144 and x["values"] == 262144 * 384 for x in whole
            )
            assert all(2 <= x["rows"] <= 12 for x in rows)
            report["arms"][tag] = dict(
                whole=max(x["relative_l2"] for x in whole),
                sample_old=max(x["relative_l2"] for x in rows),
                sample_exact=max(x["fixpipe_order_l2"] for x in rows),
                preactivation=max(x["preact_l2"] for x in rows),
            )
            stats = report["arms"][tag]
            assert stats["preactivation"] < 0.001 and max(stats.values()) < 0.01
        assert set(report["arms"]) == {"frozen", "inner16", "orbit8", "guard"}
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--controls", type=Path, nargs="+")
    ap.add_argument("--division-controls", type=Path, nargs="+")
    ap.add_argument("--aborted", type=Path, nargs="+")
    ap.add_argument("--save", type=Path, required=True)
    opts = ap.parse_args()
    assert opts.input or opts.aborted or opts.controls or opts.division_controls
    report = audit(opts.input) if opts.input else {}
    if opts.controls:
        report["controls"] = completed_controls(opts.controls)
    if opts.division_controls:
        report["division"] = completed_controls(opts.division_controls, division=True)
    if opts.aborted:
        report["aborted"] = [failed(p) for p in opts.aborted]
    opts.save.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
