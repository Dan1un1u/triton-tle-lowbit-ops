"""Report matched downstream outcomes against the original W8A8 checkpoint.

All labels are fixed before final scoring. Do not pool domains, substitute a
different denominator for PV error, or infer equivalence from a confidence
interval that spans zero. The original W8A8 and C8 runs use distinct processes.
"""
import argparse
import json
import math

import calibrated_audit as panel
import lookup_audit as lookup
import native_audit as native


def outcome(n, left, right, delta, ci, gained, lost):
    assert n > 0 and 0 <= max(left, right) <= n and min(left, right) >= 0
    assert gained + lost <= n and gained <= right and lost <= left
    assert right - left == gained - lost
    assert math.isclose(100 * (right-left) / n, delta[0], abs_tol=1e-10)
    assert len(ci) == 2 and all(len(g) == len(delta) for g in ci)
    assert all(-100 <= lo <= hi <= 100 for lo, hi in zip(*ci))
    return {
        "n": n, "reference_correct": left, "candidate_correct": right,
        "gained": gained, "lost": lost, "delta_pp": delta, "paired_95_pp": ci,
    }


def paired(panel_results, before, after):
    effects = panel_results["contrasts"][after + "-" + before]
    return outcome(
        panel_results["n"], panel_results["totals"][before][0],
        panel_results["totals"][after][0], effects["gain_pp"], effects["ci"],
        effects["won"], effects["lost"],
    )


def transition(mode):
    assert mode == "long"
    original = native.read(native.OUT / "long.json")
    matches = {x["item"]: x for x in original["matches"]}
    examples = []
    for i in range(7):
        doc = panel.load(panel.path(mode, i))
        for row in doc["rows"]:
            ref = matches.pop(row["item"])
            assert ref["block"] == doc["pv"]["benchmark"]["file"] and ref["index"] == row["index"]
            examples.append((mode, row["item"], [
                row["scores"]["bf16"][:2], ref["native"],
                row["scores"]["dev_c8"][:2], row["scores"]["dev_pv"][:2],
            ]))
    assert not matches
    return native.changes(examples)["mixed-native"]


def text_sets(mode, tables):
    full = panel.check_set(mode, panel.HOME, tables)
    out = {}
    for tag, d in full["quality"].items():
        out[tag] = {
            "counts": {arm: d["totals"][arm] for arm in ("native", *panel.ARMS)},
            "independent_units": d["groups"],
            "main_vs_native": paired(d, "native", "dev_pv"),
            "same_table_pv_only": paired(d, "dev_c8", "dev_pv"),
            "original_scales_vs_native": paired(d, "native", "stock_pv"),
        }
    if mode == "long":
        change = transition(mode)
        effect = out["long"]["main_vs_native"]
        assert change["both_parsed_net"] + change["one_unparsed_net"] == effect["gained"] - effect["lost"]
        out["long"]["choice_changes"] = change
    return out


def lookup_effect(data, before, after):
    n = data["n"]
    pair = data["pairs"][after + "-" + before]
    return outcome(
        n, round(data["means"][before][0] * n), round(data["means"][after][0] * n),
        [v * 100 for v in pair["delta"]], [[v * 100 for v in x] for x in pair["interval"]],
        pair["gains"], pair["losses"],
    )


def table_set(tables):
    spec = lookup.record.plan(lookup.record.HERE / "manifest.json")
    fresh = lookup.verify(lookup.OUT, spec, tables)["calibrated"]
    original = native.verify(native.read(native.OUT / "lookup.json"))["all"]
    n = fresh["n"]
    assert n == original["n"] == 216
    assert original["means"]["native"] == fresh["means"]["native"]
    def totals(data, name):
        return [round(x*y) for x, y in zip(data["means"][name], [n, 8*n, 8*n], strict=True)]
    return {
        "counts": {
            "native": totals(fresh, "native"),
            "stock_c8": totals(original, "c8"), "stock_pv": totals(original, "mixed"),
            "dev_c8": totals(fresh, "c8"), "dev_pv": totals(fresh, "mixed"),
        },
        "independent_units": n,
        "main_vs_native": lookup_effect(fresh, "native", "mixed"),
        "same_table_pv_only": lookup_effect(fresh, "c8", "mixed"),
        "original_scales_vs_native": lookup_effect(original, "native", "mixed"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("long", "short", "lookup", "all"), default="all")
    a = p.parse_args()
    table = panel.scale_ids(panel.read(panel.HOME / "fixed.json"))["dev_pv"]
    selected = {}
    if a.mode in ("long", "all"):
        selected.update(text_sets("long", table))
    if a.mode in ("short", "all"):
        selected.update(text_sets("short", table))
    if a.mode in ("lookup", "all"):
        selected["lookup"] = table_set(table)
    print(json.dumps(selected, allow_nan=False, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all validation checks")
    main()
