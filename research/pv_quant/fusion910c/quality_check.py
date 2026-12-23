"""Recompute paired counts, deltas and configuration pins offline from aggregate QA."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from check_results import PLAN

HERE = Path(__file__).resolve().parent
MAIN = dict(records=216, long=387, squad=512, hotpot=512)
UNSEEN = dict(squad=180, hotpot=512)


def same(a, b):
    assert isclose(a, b, abs_tol=1.0e-9), (a, b)


def ci(bounds):
    a, b = bounds
    assert isfinite(a) and isfinite(b) and -100.000000001 <= a <= b <= 100.000000001


def check_matrix(data, sizes):
    assert data["tasks"].keys() == sizes.keys()
    arms = set(data["exact"])
    assert "native" in arms and len(arms) > 1
    for name, n in sizes.items():
        ds = data["tasks"][name]
        assert n == ds["correct"]["n"]
        for metric, stats in ds.items():
            assert set(stats["rate"]) == arms
            assert stats["n"] == (8 * n if metric == "fields" else n)
            for key, x in stats["rate"].items():
                assert 0 <= x <= 1
                if "count" in stats:
                    same(x, stats["count"][key] / stats["n"])
            for pair, c in stats["comparisons"].items():
                left, right = pair.split("_minus_")
                diff = stats["rate"][left] - stats["rate"][right]
                assert c["n"] == n and c["better"] + c["worse"] <= n
                same(c["pp"], 100 * diff)
                ci(c["interval"])
                if metric == "correct":
                    assert stats["count"][left] == c["both_correct"] + c["better"]
                    assert stats["count"][right] == c["both_correct"] + c["worse"]
                    assert c["both_correct"] + c["better"] + c["worse"] <= n
    for key, member in data["exact"].items():
        totals = [t["correct"]["count"][key] for t in data["tasks"].values()]
        assert sum(totals) == member["correct"]
        assert sum(sizes.values()) == member["n"]
        same(member["fraction"], sum(totals) / sum(sizes.values()))
        same(
            member["macro"],
            fmean(t["correct"]["rate"][key] for t in data["tasks"].values()),
        )
    for pair, c in data["paired"].items():
        left, right = (data["exact"][k] for k in pair.split("_minus_"))
        same(c["macro_pp"], 100 * (left["macro"] - right["macro"]))
        same(c["pooled_pp"], 100 * (left["fraction"] - right["fraction"]))
        ci(c["macro_ci"])
        ci(c["pooled_ci"])
        if "by_source" in data:
            z = data["by_source"]
            assert z["questions"] == sizes["squad"]
            assert 1 < z["documents"] <= z["questions"]
            for label in ("macro", "pooled"):
                same(z["stratified"][pair][label + "_pp"], c[label + "_pp"])
                ci(z["stratified"][pair][label + "_ci"])
    if "without_pilot" in data:
        # The fixed-table ablation predates the redundant pilot_excluded field.
        # Its retained counts and exact pooled rates are still checked below.
        if "pilot_excluded" in data:
            assert data["pilot_excluded"] == dict.fromkeys(sizes, 16)
        else:
            assert "table_ids" in data and set(data["configs"]) == {"projected"}
        check_matrix(data["without_pilot"], {d: n - 16 for d, n in sizes.items()})


def check_plan(signal, plan):
    assert signal == plan
    h = sha256(json.dumps(signal, sort_keys=True).encode()).hexdigest()
    assert h[:16] == PLAN


def verify_followups(root, plan):
    # Confirm each follow-up used the selected binaries, the same native
    # answers, and the declared subset. The reserved set is never pooled into
    # development or used to adjust quantization settings.
    from reserved import DIVISION
    from tasks import RESERVED
    from confirm_gate import tag

    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    controls = read("heldout")
    hold = read("heldout-precise")
    assert controls["board"] == hold["board"] == 7
    assert controls["manifest"] == hold["manifest"] == RESERVED
    assert hold["signature"] == DIVISION
    assert all(hold["sources"][k] == v for k, v in controls["sources"].items())
    assert all(hold["exact"][k] == v for k, v in controls["exact"].items())
    assert hold["configs"]["fused"] == plan
    reference = hold["configs"]["precise"]
    assert tag(reference) == DIVISION
    copy = reference.copy()
    assert copy.pop("swiglu")["variant"] == "div" and copy == plan
    check_matrix(hold, UNSEEN)
    print(
        "Reserved 692", hold["exact"]["precise"], hold["paired"]["precise_minus_native"]
    )

    panel = read("choices3")
    assert panel["board"] == 3 and panel["repeat"]["board"] == 7
    assert panel["configs"]["precise"] == reference
    variant = panel["configs"]["ordered"].copy()
    assert variant.pop("reduction")[0] == "scaled" and variant == reference
    assert panel["groups"] == dict(
        a_table=PLAN, precise=DIVISION, ordered=tag(panel["configs"]["ordered"])
    )
    check_matrix(panel, MAIN)
    print(
        "Direct on board 3",
        panel["exact"]["precise"],
        panel["paired"]["precise_minus_native"],
    )


def verify(root, expanded=False):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    plan = read("release6")["groups"][PLAN]["config"]
    for file, sizes, board, arm in (
        ("quality", MAIN, 7, "wide"),
        ("quality6", MAIN, 6, "fused"),
        ("heldout", UNSEEN, 7, "fused"),
    ):
        data = read(file)
        assert data["board"] == board
        signal = data["configs"][arm]
        if arm == "wide":
            assert signal["value"] is None and signal["token"] is None
            signal = dict(signal, value=plan["value"], token=plan["token"])
        check_plan(signal, plan)
        check_matrix(data, sizes)
        if file == "heldout":
            from tasks import RESERVED

            assert data["manifest"] == RESERVED and data["signature"] == PLAN
        print(
            file,
            arm,
            data["exact"][arm]["correct"],
            "vs native",
            data["exact"]["native"]["correct"],
            "of",
            sum(sizes.values()),
            data["paired"][arm + "_minus_native"],
        )

    if expanded:
        verify_followups(root, plan)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, default=HERE / "evidence")
    cli.add_argument("--expanded", action="store_true")
    args = cli.parse_args()
    verify(args.path, args.expanded)
