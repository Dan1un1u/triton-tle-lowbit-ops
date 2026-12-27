"""Re-evaluate saturation protection on identical live packed tensors.

Cases are selected by numerical diagnostics, never by answer correctness.
These are stress cases and cannot estimate how often an error occurs.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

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


def own_proof(replay, runs):
    """Verify the newly selected board and both raw runs, not an archive PCI address."""
    import receipt

    recipe = read(ROOT / "b82h-release.json")
    site = read(ROOT / "b82-thresholds.json")
    info = receipt.origin(replay)
    op = receipt.op_check(replay, NEW, 256)
    assert op == receipt.op_check(replay, OLD, 256)
    assert set(op["cases"]) == {(dt, n, 47, 256) for dt in ("bf16", "fp16") for n in guard_cross.KEYS}
    assert info["scaffold"] == site["source"] == recipe["source"]
    assert info["image"] == site["image"]
    assert op["binary"] == site["binary"] == recipe["binary"] and op["stage"] == site["stage"]
    tested = dict(pci=info["pci"], image=info["image"], proof=op)
    twins = []
    for folder in runs:
        launch = read(folder / "run.json")
        data = read(folder / "guard-cross.json")
        assert launch["tested"] == json.loads(json.dumps(tested))
        assert launch["pinned"] == info["scaffold"] and launch["probe"] == data["probe"]
        assert launch["source"] == info["source"]
        pci, node = (folder / "device.txt").read_text().split()[:2]
        assert pci == info["pci"] and launch["args"][launch["args"].index("--gpu") + 1] == node
        assert (folder / "image.txt").read_text().strip() == info["image"]
        assert receipt.sha(folder / "pv_wave.so") == op["binary"]
        assert receipt.sha(folder / "proof.json") == op["sha256"]
        # The launcher runs outside the container. Inside, the copied runner
        # is the original pinned version. Only the probe modules are replaced.
        probe = launch["probe"].copy()
        probe.pop("runner.py")
        assert set(probe) == {
            "grid.py",
            "front_error.py",
            "guard_cross.py",
            "repair_math.py",
            "sensitive.py",
        }
        for name, h in {**info["source"], **probe}.items():
            assert receipt.sha(folder / name) == h, name
        twins.append(data)
    return twins, (int(info["pci"][5:7], 16), op["sha256"])


def analyze(twins, grids, local=None):
    reasons, repairs = plan(grids)
    sites = guard_cross.selected_sites(list(reasons))
    trial = read(ROOT / "b82-thresholds.json")
    trial["diagnostics"] = references(grids, sites)
    proof = hashlib.sha256((ROOT / "b82-screen.json").read_bytes()).hexdigest()
    if local is not None:
        trial["board"], proof = local
        trial["op"] = proof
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
    p.add_argument("--replay", type=Path, help="New same-card 82-family operator replay for both rules")
    p.add_argument("--runs", nargs=2, type=Path, help="Fresh guard-cross folders from the same board")
    a = p.parse_args()
    if bool(a.replay) != bool(a.runs) or (a.sites and a.runs):
        p.error("Supply both --replay and --runs, separately from --sites")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    grids = archives()
    if a.sites:
        print(*plan(grids)[0])
        return
    if a.runs:
        twins, local = own_proof(a.replay, a.runs)
    else:
        twins, local = [read(ROOT / f"b82-sites-{v}.json") for v in (OLD, NEW)], None
    print(
        json.dumps(
            analyze(twins, grids, local),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
