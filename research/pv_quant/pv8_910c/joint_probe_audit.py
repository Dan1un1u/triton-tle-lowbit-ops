"""Tie K and V calibration probes to the same PV input and frozen page map."""

import argparse
import json
import math
from pathlib import Path

import key_probe_audit as kp
from score_path_audit import BASE, HOME, combine, digest, load

MINIMUM = ("s8_stock", "s8_dev", "f16_dev")
COLUMNS = {
    f"{dtype}_{k}_{v}"
    for dtype in ("s8", "f16")
    for k in ("stock", "dev")
    for v in ("stock", "dev")
} | {t + "_pv" for t in MINIMUM}


def validate(d):
    mode = d["mode"]
    assert mode in ("stress", "all")
    keys = load(HOME / f"key_{mode}.json")
    vals = load(HOME / f"value_{mode}.json")
    kp.check(keys)
    assert d["input"] == vals["input"] == keys["input"]
    assert d["source"] == digest(BASE / "joint_probe.py")
    wide = load(BASE / "diagnostics" / "mixed" / "plan.json")["layers"]["32768"]
    for x, k, v in zip(d["rows"], keys["rows"], vals["rows"], strict=True):
        for c in ("rank", "layer", "rows", "fallback", "reference"):
            assert x[c] == k[c] == v[c]
        assert x["dev"] == k["dev"] and len(x["value"]) == 64
        assert x["measured"] == k["measured"]
        assert x["depth"] == (6 if x["layer"] in wide else 3)
        assert set(x["score"]) == COLUMNS and set(x["changes"]) == set(MINIMUM)
        for a, b in list(x["score"].values()) + list(x["changes"].values()):
            assert 0 <= a and b > 0 and math.isfinite(a + b)
        assert len({y[1] for y in x["score"].values()}) == 1
        for t in ("stock", "dev"):
            assert x["score"]["s8_" + t + "_stock"] == k["score"][t + "_cache"]
        # The original single-factor V ablation ran the sample with a different
        # thread count. Only the final fp64 reduction can differ in its last bits.
        for a, b in zip(x["score"]["s8_stock_dev"], v["score"]["s8_dev"], strict=True):
            assert math.isclose(a, b, rel_tol=1e-13, abs_tol=0)
    return report(d["rows"])


def report(rows):
    return {
        "n": len(rows),
        "errors": combine(rows, "score"),
        "added": combine(rows, "changes"),
        "peak": {
            n: max(math.sqrt(x["changes"][n][0] / x["changes"][n][1]) for x in rows)
            for n in MINIMUM
        },
        "lower": {
            n: sum(x["score"][n][0] < x["score"]["s8_stock_stock"][0] for x in rows)
            for n in sorted(COLUMNS)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HOME)
    folder = p.parse_args().folder
    a = load(folder / "joint_all.json")
    b = load(folder / "joint_stress.json")
    out = {"all": validate(a), "stress": validate(b)}
    bykey = {(r["rank"], r["layer"]): r for r in a["rows"]}
    for x in b["rows"]:
        idx = x["rank"], x["layer"]
        assert x["value"] == bykey[idx]["value"]
        out[f"r{idx[0]}_l{idx[1]}"] = report([x])
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
