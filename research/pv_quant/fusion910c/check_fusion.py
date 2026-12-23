"""Offline checks for inference records that can be shared without raw requests."""

import argparse
import json
from math import isclose
from pathlib import Path

from bridge import PINS, tag
from upper_mass import ORDERED_LIMIT
from check_results import PLAN, verify_release
from quality_check import check_matrix, MAIN, UNSEEN
from reserved import DIVISION
from risk_map import protect, TAIL9

HERE = Path(__file__).resolve().parent


def paired_timing(study, controls):
    verify_release(study)
    runs = study["runs"]
    assert set(controls) == {study["sources"][label] for label in runs}
    for label, row in runs.items():
        hit = controls[study["sources"][label]]
        assert hit["signature"] == row["signature"]
        assert hit["board"] == study["board"]
        assert set(hit["arms"]) == {"frozen", "inner16", "orbit8", "guard"}
        for point in hit["arms"].values():
            assert 0 <= point["preactivation"] < 0.001
            assert all(0 <= x < 0.01 for x in point.values())
        layer = study["groups"][row["signature"]]["config"]
        n = len(layer["orbit"])
        assert row["route"] == dict(control16=24, pv16=n * 3, mix16=(40 - n) * 3)


def risk(summary, counted):
    assert counted["sources"] == sorted(summary["sources"])
    assert counted["documents"] == summary["documents"]
    assert counted["flagged"] == summary["all"]["matched_pv"]["at_or_above_1pct"]
    for k in ("by_task", "by_context", "by_arm"):
        assert sum(counted[k].values()) == counted["flagged"]
    for k in ("locations", "peak_head_by_tensor"):
        assert sum(q[-1] for q in counted[k]) == counted["flagged"]
    assert sum(z[3] for z in counted["flag_changes"]) == summary["changed_flags"]
    assert (
        sum(q["at_or_above_1pct"] for q in counted["layers"].values())
        == counted["flagged"]
    )
    for key in ("by_arm", "by_context"):
        for k, t in summary[key].items():
            assert counted[key].get(k, 0) == t["matched_pv"]["at_or_above_1pct"]
    assert counted["single_row_peak"][0] == summary["worst_single_row"]


def measurements(pack):
    # Average forward and reverse first, never double count requests.
    from statistics import fmean, median

    ref = pack["arms"]["bf16"]["per_input_ms"]
    n = len(ref)
    assert n in (64, 256)
    for name, arm in pack["arms"].items():
        if name == "bf16":
            continue
        sample = arm["per_input_ms"]
        assert len(sample) == n
        stats = arm["vs_bf16"]
        assert stats["n"] == n
        assert sum(p["n"] for p in stats["tasks"].values()) == n
        ratios = [b[-1] / c[-1] for b, c in zip(ref, sample)]
        assert isclose(median(ratios), stats["wall_median_ratio"])
        assert sum(x >= 1.5 for x in ratios) == stats["requests_at_least_1_5"]
        for i in range(3):
            base = fmean(row[i] for row in ref)
            trial = fmean(row[i] for row in sample)
            assert isclose(stats["baseline_mean_ms"][i], base)
            assert isclose(stats["mean_ms"][i], trial)
            assert isclose(stats["ratio"][i], base / trial)
        repeat = arm["repeat_128"]
        assert 0 <= repeat["different"] <= repeat["total"] == n
        assert repeat["different"] == sum(repeat["different_by_task"].values())


def graph_pair(forward, reverse, policy):
    assert forward["board"] == reverse["board"]
    assert forward["source"] != reverse["source"]
    assert forward["config"] == reverse["config"]
    assert tag(forward["config"]) == policy
    for report, direction in ((forward, "forward"), (reverse, "reverse")):
        assert report["order"] == direction
        assert {k: report[k] for k in PINS} == PINS
        for mode, n in (("fixed", 16), ("natural", 64)):
            cell = report[mode]
            assert cell["requests"] == cell["equal_outputs"] == n
            assert set(cell["per_host"]) == {"arg_cache", "typed"}
            assert sum(cell["route"].values()) == 144
            assert all(0 <= z <= n for z in cell["saved"]["faster"])
            for x, (lo, hi) in zip(
                cell["saved"]["paired_saved_ms"], cell["saved"]["paired_ci_ms"]
            ):
                assert lo <= x <= hi


def recovered_tiles(before, after, sample):
    assert before["full"] and after["full"]
    assert before["reference"] == after["reference"]
    assert sample["source"] == after["input"]
    for pack, upper in ((before, 52), (after, 68)):
        assert len(pack["rows"]) == 6
        for row in pack["rows"]:
            assert row["log_upper"] == upper
            assert not (row["mask_mismatch"] or row["nonfinite"] or row["low"])
            assert row["predicted_by_upper"][str(upper)] == row["rejected"]
    recovered = sample["recovered_tiles"]
    assert recovered == sample["old_tiles"] - sample["new_tiles"]
    assert recovered == sum(r["tiles"] for r in sample["per_tensor"])
    assert sample["checked"] == 288
    aggregate = sample["aggregate"]
    assert aggregate["rows"] == 128 * recovered
    assert aggregate["over52"] == sum(row["high"] for row in after["rows"])
    for k, values in aggregate["comparison"].items():
        assert values["tile_max"] == max(
            r["comparison"][k]["tile_max"] for r in sample["per_tensor"]
        )
        for stats in (values, values["high_only"]):
            assert isclose(
                stats["l2"] ** 2,
                stats["error_sq"] / stats["reference_sq"],
                rel_tol=1e-6,
            )
    assert aggregate["comparison"]["torch"]["tile_max"] < 0.01


def main(root):
    def read(label):
        return json.loads((root / (label + ".json")).read_bytes())

    ref = read("fresh7")
    paired_timing(ref, read("fresh7Checks")["division"])
    assert list(ref["groups"]) == [DIVISION]
    quality = read("precise7")
    hold = read("heldout-precise")
    check_matrix(quality, MAIN)
    check_matrix(hold, UNSEEN)
    assert ref["board"] == quality["board"] == hold["board"] == 7
    assert (
        ref["groups"][DIVISION]["config"]
        == quality["configs"]["precise"]
        == hold["configs"]["precise"]
    )
    for key in ("records", "squad", "hotpot", "long"):
        assert ref["sources"]["n-" + key] == quality["sources"]["n-" + key]
    for ds in ("quality", "quality6", "projected3"):
        check_matrix(read(ds), MAIN)
    shadow = read("shadow6")
    assert tag(shadow["config"]) == PLAN
    risk(shadow, read("risk6"))
    assert protect(read("risk6")) == TAIL9
    assert (
        sum(k["rejected"] for k in read("massProfile6")["by_location"])
        == shadow["rejected_tiles"]
    )
    for k in ("limitDocs", "jointDocs"):
        measurements(read(k))
    paired_timing(read("steady3"), read("steady3Checks")["division"])
    recovered_tiles(read("scan-stressL3"), read("scan-raisedHard3"), read("recovered3"))
    from fix_ir import audit

    audit(read("fix-ir7"))
    tail = read("speedTail7")
    paired_timing(tail, read("speedTail7Checks")["division"])
    base = tail["groups"][DIVISION]["config"]
    assert base == quality["configs"]["precise"]
    assert tail["groups"]["e60c565ffafa6277"]["config"] == dict(base, orbit=TAIL9)
    graph_pair(read("abi3fwd"), read("abi3rev"), "49d2fa4bf37140cf")
    graph_pair(read("uabi3fwd"), read("uabi3rev"), ORDERED_LIMIT)
    print(
        "Verified the KV ablation, precision follow-up, timing, workload means and floating PV differences."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE / "evidence")
    main(ap.parse_args().root)
