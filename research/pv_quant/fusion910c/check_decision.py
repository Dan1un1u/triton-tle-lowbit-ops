"""Audit the held-out quality and graph runs for the two final 910C policies.

Only Python's standard library and the local Python sources are needed. No
network or accelerator access. Every rate uses matched records from one board.
"""

from math import isclose
from pathlib import Path
from statistics import fmean
import argparse
import json

import bridge
from confirm_policy import verify_anchor
from check_fusion import graph_pair, paired_timing, measurements, trace_summary
from quality_check import check_matrix, MAIN, UNSEEN
from quality_matrix import policy
import tasks
import workload
from workload_audit import compare

HERE = Path(__file__).resolve().parent
CANDIDATES = {"bound": bridge.BOUND, "bound9": bridge.BOUND9}
LAYERS = {"bound": 4, "bound9": 13}


def shape(label):
    n = LAYERS[label]
    return dict(control16=24, pv16=n * 3, mix16=(40 - n) * 3)


def numbers_equal(left, right):
    if isinstance(left, (int, float)):
        assert isclose(left, right, rel_tol=1e-10, abs_tol=1e-8)
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            numbers_equal(a, b)
    else:
        assert isinstance(left, dict) and left.keys() == right.keys()
        for k, v in left.items():
            numbers_equal(v, right[k])


def check_workload(pack, policy_config, grades, linked, label):
    code = CANDIDATES[label]
    check_matrix(grades, MAIN)
    check_matrix(linked, dict.fromkeys(MAIN, 64))
    assert grades["board"] == linked["board"] == pack["board"]
    assert pack["prompts"] == linked["prompts"] == workload.FOLLOWUP
    assert linked["timing"] == pack["sources"]
    assert linked["policy"] == code
    assert all(grades["sources"][k] == s for k, s in linked["scored"].items())
    assert all(
        pack["sources"]["n-" + name] == grades["sources"]["n-" + name] for name in MAIN
    )
    measured = pack["arms"]["bound"]
    assert measured["config"] == policy_config == grades["configs"][label]
    assert measured["layers"] == shape(label)
    assert set(pack["arms"]) == {"bound", "bf16"} and pack["per_task"] == 64
    assert set(linked["answers"]) == set(MAIN)
    for name, reply in linked["answers"].items():
        assert reply["n"] == 64
        assert all(0 <= reply["both"] <= reply[k] <= 64 for k in workload.DIRECTIONS)
        assert reply["both"] <= 64 - measured["repeat_128"]["different_by_task"][name]
    assert linked["same_both"] == sum(r["both"] for r in linked["answers"].values())
    assert linked["same_both"] == 256
    measurements(pack)
    # The saved array follows the forward interleave, one example per task in
    # every round. Use ranks within each task (no prompt hashes are committed).
    sequence = [(task, i) for i in range(64) for task in workload.SETS]
    baseline = pack["arms"]["bf16"]["per_input_ms"]
    trial = measured["per_input_ms"]
    assert len(baseline) == len(trial) == len(sequence)
    stats = compare(dict(zip(sequence, zip(baseline, trial))), large=True)
    numbers_equal(stats, measured["vs_bf16"])
    # Regression check on this published, paired set. Individual timings
    # outside these two runs need not clear the threshold.
    assert stats["requests_at_least_1_5"] == 256 and stats["ratio"][-1] >= 1.5
    for arm in pack["arms"].values():
        loads = arm["loads"]
        assert set(loads) == set(workload.DIRECTIONS)
        for t in range(3):
            numbers_equal(
                fmean(v["mean_ms"][t] for v in loads.values()),
                fmean(x[t] for x in arm["per_input_ms"]),
            )


def check_trajectory(sample, label, grades):
    assert sample["signature"] == CANDIDATES[label]
    assert sample["tokens_identical"] and sample["graph_steps"] == [127, 127]
    assert sample["board"] == grades["board"]
    assert sample["matched"] == grades["sources"][label + "-long0"]
    counts = shape(label)
    assert set(sample["arms"]) == set(counts) and sample["all"]["count"] == 288
    for arm, row in sample["arms"].items():
        assert row["count"] == 2 * counts[arm]
    assert (
        sum(row["rejects"] for row in sample["arms"].values())
        == sample["all"]["rejects"]
    )
    for key in ("implementation", "floating_pv"):
        assert sample["all"][key]["max"] == max(
            r[key]["max"] for r in sample["arms"].values()
        )
        for row in [sample["all"], *sample["arms"].values()]:
            stat = row[key]
            assert 0 <= stat["pooled"] <= stat["max"]
            assert stat["at"][0] in (0, 1) and 0 <= stat["at"][1] < 48
            assert stat["at"][2] in (16384, 24576, 32768)
    assert sample["all"]["implementation"]["max"] < 0.01


def compare_choices(a, b):
    """Use only policy pairs with identical native, BF16 and prompt controls."""
    assert a["prompts"] == b["prompts"] == workload.FOLLOWUP
    assert a["board"] == b["board"] and a["model"] == b["model"]
    assert a["arms"]["bf16"] == b["arms"]["bf16"]
    for k in a["sources"].keys() & b["sources"].keys():
        assert a["sources"][k] == b["sources"][k]
    points = [(ds, i) for i in range(64) for ds in workload.SETS]
    x, y = (g["arms"]["bound"] for g in (a, b))
    assert bridge.tag(x["config"]) == bridge.BOUND
    assert bridge.tag(y["config"]) == bridge.BOUND9
    times = list(zip(x["per_input_ms"], y["per_input_ms"]))
    assert len(times) == len(points)
    result = compare(dict(zip(points, times)), large=True)
    return {
        "delta_ms": [fmean(y[j] - x[j] for x, y in times) for j in range(3)],
        "overhead_pct": 100 * (1 / result["ratio"][-1] - 1),
        "interval_pct": [100 * (1 / r - 1) for r in result["wall_ci"][::-1]],
        "faster": sum(y[-1] < x[-1] for x, y in times),
    }


def cross_board(load):
    record = load("boundRepro")
    check_matrix(record, MAIN)
    original, other = load("certCompare3"), load("policyGrades7")
    assert (record["board"], record["other_board"]) == (3, 7)
    assert (
        record["configs"]["bound"]
        == original["configs"]["bound"]
        == other["configs"]["bound"]
    )
    assert record["configs"]["ordered"] == original["configs"]["ordered"]
    assert all(original["sources"][k] == v for k, v in record["sources"].items())
    assert all(other["sources"][k] == v for k, v in record["other_sources"].items())
    for key, count in MAIN.items():
        for label in ("same_policy", "change_policy"):
            item = record[label][key]
            assert item["n"] == count
            assert 0 <= item["changed_correctness"] <= item["changed_tokens"] <= count
        c = record["tasks"][key]["correct"]["comparisons"]["bound_minus_ordered"]
        assert (
            c["better"] + c["worse"]
            == record["change_policy"][key]["changed_correctness"]
        )
        assert record["same_policy"][key]["changed_correctness"] >= abs(
            original["tasks"][key]["correct"]["count"]["bound"]
            - other["tasks"][key]["correct"]["count"]["bound"]
        )
    for seed, audit in record["extra"].items():
        pack = load("certCompare3-" + seed)
        assert all(pack["sources"][k] == v for k, v in audit["sources"].items())
        for metric in ("fields", "correct"):
            counts = pack["tasks"]["records"][metric]["count"]
            assert all(
                counts[k] == v for k, v in audit["metrics"][metric]["count"].items()
            )
    for metric in ("fields", "correct"):
        for role, n in record["additional_records"][metric]["count"].items():
            assert (
                sum(
                    item["metrics"][metric]["count"][role]
                    for item in record["extra"].values()
                )
                == n
            )
    return sum(z["changed_tokens"] for z in record["same_policy"].values())


def check_range(load):
    from timing import compare as differences
    from upper_mass import DIRECT_LIMIT

    study, official = load("broad3"), load("certMany3")
    assert study["board"] == official["board"] == 3 and not study["ordered"]
    assert study["selection"] == dict(first_per_task=16, count_per_task=64)
    group = load("rangeTime3")["groups"]
    assert group[DIRECT_LIMIT]["config"] == study["wide_config"]
    assert list(g["config"] for k, g in group.items() if k != DIRECT_LIMIT) == [
        study["legacy_config"]
    ]
    for name in ["broad3BF", "broad3BR", *("n-" + k for k in MAIN)]:
        assert study["sources"][name] == official["sources"][name]
    assert (
        official["arms"]["bf16"]["per_input_ms"]
        == study["arms"]["bf16"]["per_input_ms"]
    )
    measurements(study)
    seq = [(task, i) for i in range(64) for task in workload.SETS]
    arms = study["arms"]
    old, new = (arms[k]["per_input_ms"] for k in ("legacy", "wide"))
    numbers_equal(study["ms"], differences(old, new))
    for x, y, built in [
        (old, new, study["paired"]),
        (arms["bf16"]["per_input_ms"], old, arms["legacy"]["vs_bf16"]),
        (arms["bf16"]["per_input_ms"], new, arms["wide"]["vs_bf16"]),
    ]:
        numbers_equal(built, compare(dict(zip(seq, zip(x, y))), large=True))


def check_lookup(load):
    from seeded import SEEDS

    pack = load("lookup7both")
    primary = load("policyGrades7")
    check_matrix(pack, {"records": 648})
    assert pack["board"] == primary["board"] == 7
    assert pack["configs"] == primary["configs"]
    assert pack["model"] == load("policyMulti7bound")["model"]
    assert set(pack["by_set"]) == set(pack["sources"]) == {
        "primary",
        *map(str, SEEDS),
    }
    for k, v in pack["sources"]["primary"].items():
        assert v == primary["sources"][k]
    for metric in ("fields", "correct"):
        counts = pack["by_set"]["primary"][metric]["count"]
        assert counts == primary["tasks"]["records"][metric]["count"]
        combined = pack["tasks"]["records"][metric]
        assert sum(g[metric]["n"] for g in pack["by_set"].values()) == combined["n"]
        for key, n in combined["count"].items():
            assert n == sum(
                sample[metric]["count"][key] for sample in pack["by_set"].values()
            )
    return pack["tasks"]["records"]["correct"]["count"]


def main(root):
    def load(name):
        return json.loads((root / (name + ".json")).read_bytes())

    check_range(load)
    attn, share = trace_summary(load("finalTrace6"))
    print(f"Profiled attention and preparation: {attn:.2f} ms, {share:.2f}%")
    expected = {}
    for board, label, forward, reverse in [
        (3, "bound", "uabi3fwd", "uabi3rev"),
        (6, "bound", "bindWideF", "bindWideR"),
        (7, "bound", "p7-bindWideF", "p7-bindWideR"),
        (7, "bound9", "p7-bindLong9F", "p7-bindLong9R"),
        (6, "bound9", "p6-bindLong9F", "p6-bindLong9R"),
    ]:
        a, b = load(forward), load(reverse)
        assert a["board"] == board and a["model"] == b["model"]
        pre_host = bridge.ordered_tag(a["config"])
        graph_pair(a, b, pre_host)
        cfg = dict(policy(a["config"]), binding=bridge.PINS)
        assert cfg == expected.setdefault(label, cfg)
        assert bridge.tag(cfg) == CANDIDATES[label] == bridge.PAIRED[pre_host]
    assert expected["bound9"] == dict(
        expected["bound"], orbit=expected["bound9"]["orbit"]
    )
    runs = {}
    for name, board, labels in [
        ("certTime3", 3, ["bound"]),
        ("finalTime6", 6, ["bound"]),
        ("policyPair7", 7, ["bound", "bound9"]),
    ]:
        group = load(name)
        assert group["board"] == board and len(group["bf16"]["labels"]) == 2
        paired_timing(group, load(name + "Checks")["division"])
        native = group["native"]
        assert native["n"] == 64 and len(native["process_ms"]) == 4
        assert len(native["times_ms"]) == len(native["speed_vs_bf16"]) == 3
        for index, value in enumerate(native["times_ms"]):
            assert value > 0
            numbers_equal(
                group["bf16"]["fixed"][index] / value,
                native["speed_vs_bf16"][index],
            )
        for label in labels:
            data = group["groups"][CANDIDATES[label]]
            assert data["config"] == expected[label] and len(data["labels"]) == 2
            for mode in ("fixed", "natural"):
                times = data[mode]
                print(
                    board,
                    label,
                    mode,
                    "ms",
                    [round(x, 2) for x in times["times_ms"]],
                    "ratio",
                    [round(x, 4) for x in times["speed_vs_bf16"]],
                )
        runs[board] = group

    for name, sizes, manifests in [
        ("fresh1024", {"hotpot": 1024}, tasks.CONFIRM),
        ("repeat692", UNSEEN, {"reserved692": tasks.RESERVED}),
    ]:
        result = load(name)
        check_matrix(result, sizes)
        assert result["board"] == 6 and result["signature"] == bridge.BOUND
        assert result["configs"] == {"bound": expected["bound"]}
        assert result["manifests"] == manifests
        assert set(result["sources"]) == set(manifests)
        full = load(name + "-paired")
        verify_anchor(result, full)
        check_matrix(full, sizes)
        assert full["configs"] == expected
        print(
            name,
            "Orbit extension",
            full["exact"]["bound9"],
            full["paired"]["bound9_minus_bound"],
        )
        print(
            name, result["exact"], result["paired"]["bound_minus_native"]["pooled_ci"]
        )

    for board, label, metrics, large, same, capture in [
        (3, "bound", "certCompare3", "certMany3", "gradedTimes3", "actual3"),
        (
            7,
            "bound",
            "policyGrades7",
            "policyMulti7bound",
            "policyJoint7bound",
            "p7-served4-check",
        ),
        (
            7,
            "bound9",
            "policyGrades7",
            "policyMulti7bound9",
            "policyJoint7bound9",
            "p7-served9-check",
        ),
    ]:
        grades, pack, scores, proof = [load(k) for k in (metrics, large, same, capture)]
        assert grades["board"] == board and pack["model"] == runs[board]["model"]
        assert all(
            grades["sources"]["n-" + k] == runs[board]["sources"]["n-" + k]
            for k in MAIN
        )
        check_workload(pack, expected[label], grades, scores, label)
        check_trajectory(proof, label, grades)
        row = pack["arms"]["bound"]["vs_bf16"]
        print(
            board,
            label,
            "ratio over 256",
            [round(x, 4) for x in row["ratio"]],
            "met 1.5",
            row["requests_at_least_1_5"],
            "matched scores",
            scores["same_both"],
            "max implementation error",
            proof["all"]["implementation"]["max"],
        )
    print(
        "Paired 13-vs-4 Orbit cost",
        compare_choices(load("policyMulti7bound"), load("policyMulti7bound9")),
    )
    for name in ("certCompare3-2026122500", "certCompare3-2026123000"):
        sample = load(name)
        check_matrix(sample, {"records": 216})
        assert sample["board"] == 3 and sample["configs"]["bound"] == expected["bound"]
    first = load("actual3")
    second = load("p7-served4-check")
    for k in ("signature", "sample", "all", "arms"):
        assert first[k] == second[k]
    assert second["sample"] == load("p7-served9-check")["sample"]
    different = cross_board(load)
    assert different == 0
    print("Changed 128-token outputs across two boards", different)
    print("All-eight correct on the three matched lookup sets", check_lookup(load))
    print(
        "Verified release controls, W8A8 pairs, graph coverage and per-layer numerical checks."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "evidence")
    main(p.parse_args().root)
