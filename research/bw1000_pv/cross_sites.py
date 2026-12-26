"""Re-evaluate saturation protection on identical live packed tensors.

Cases are selected by numerical diagnostics, never by answer correctness.
These are stress cases and cannot estimate how often an error occurs.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict

import grid_compare
import guard_cross
import locate
from sensitive_check import ITEMS, ROOT, read

OLD, NEW = guard_cross.ARMS


def token(site):
    return ":".join(map(str, site))


def select(pairs):
    """All PV outliers plus the worst level and two extrema of the change per chunk."""
    groups = defaultdict(list)
    chosen = defaultdict(list)
    repaired = []
    for site, x, y in pairs:
        a, b = x["pv_only_l2"], y["pv_only_l2"]
        assert all(math.isfinite(t) and t >= 0 for t in (a, b))
        if x["waves"] or y["waves"]:
            # Emergency rows use a different numerical reference and a separate proof.
            if max(a, b) >= 0.01:
                repaired.append(token(site))
            continue
        groups[site[2]].append((site, a, b))
        if max(a, b) >= 0.01:
            chosen[site].append("at_least_one_pct")
    for rows in groups.values():
        for label, score in (
            ("new_max", lambda a, b: b),
            ("increase", lambda a, b: b - a),
            ("decrease", lambda a, b: a - b),
        ):
            site = max(rows, key=lambda r: (score(*r[1:]), r[0]))[0]
            chosen[site].append(label)
    return {token(k): v for k, v in sorted(chosen.items())}, sorted(repaired)


def split(aa, ab, ba, bb):
    """First subscript indicates the trajectory, second indicates the local rule.

    Use an arithmetic average of the two possible orders of switching. Report
    local effects separately on each trajectory as they need not be equal.
    Positive means less error for 1119. All distances are relative L2 ratios.
    """
    assert all(math.isfinite(t) and t >= 0.0 for t in (aa, ab, ba, bb))
    direct = 0.5 * ((aa - ab) + (ba - bb))
    earlier = 0.5 * ((aa - ba) + (ab - bb))
    assert abs(direct + earlier - (aa - bb)) < 1.0e-10
    return dict(
        old_inputs=aa - ab,
        new_inputs=ba - bb,
        mean_local=direct,
        mean_input_change=earlier,
        observed=aa - bb,
        interaction=(aa - ab) - (ba - bb),
    )


def archives():
    return {v: locate.archived(v) for v in (OLD, NEW)}


def plan(grids):
    assert set(grids) == {OLD, NEW}
    return select(grid_compare.joined(grids[OLD], grids[NEW]))


def references(grids, selected):
    panel = defaultdict(dict)
    for v, data in grids.items():
        assert list(ITEMS) == data["fields"]
        for part in data["parts"]:
            for r in part["requests"]:
                s, i = pos = (r["shard"], r["index"])
                if pos not in selected:
                    continue
                assert v not in panel[pos]
                checked = [
                    dict(zip(ITEMS, a, strict=True))
                    for a in r["measurements"]
                    if tuple(a[:2]) in selected[pos]
                ]
                assert {(m["keys"], m["layer"]) for m in checked} == set(selected[pos])
                panel[pos][v] = dict(
                    variant=v, input_hash=r["input_hash"], output_hash=r["output_hash"], checked=checked
                )
    assert set(panel) == set(selected)
    for x in panel.values():
        assert set(x) == {OLD, NEW} and x[OLD]["input_hash"] == x[NEW]["input_hash"]
    return [dict(shard=s, index=i, results=list(pair.values())) for (s, i), pair in sorted(panel.items())]


def analyze(twins, grids):
    reasons, repairs = plan(grids)
    sites = guard_cross.selected_sites(list(reasons))
    trial = read(ROOT / "b82-thresholds.json")
    trial["diagnostics"] = references(grids, sites)
    proof = hashlib.sha256((ROOT / "b82-screen.json").read_bytes()).hexdigest()
    matrix = guard_cross.analyze(twins, trial, proof, sites)
    result = {}
    for name, why in reasons.items():
        pair = [matrix[f"{name}:{v}"] for v in (OLD, NEW)]
        values = [row["formulas"][str(v)]["pv"] for row in pair for v in (OLD, NEW)]
        result[name] = dict(
            reason=why,
            pv_errors=values,
            changed=[row["changed"] for row in pair],
            relative_output_delta=[row["delta"] for row in pair],
            effects=split(*values),
        )
    return dict(sites=result, separate_rescue_outliers=repairs, requests=len(sites))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites", action="store_true", help="Print sites for both guard-cross runs")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    grids = archives()
    if a.sites:
        print(*plan(grids)[0])
        return
    print(
        json.dumps(
            analyze([read(ROOT / f"b82-sites-{v}.json") for v in (OLD, NEW)], grids),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
