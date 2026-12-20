"""Check V-only input controls against the independently recomputed score panel."""

import argparse
import json
import math
from pathlib import Path
from hashlib import sha256

from prefix_control import BASE, PREFIXES, FACTORS, transform
from score_path_audit import HOME, combine, load, validate


def verified(d, ref):
    validate(ref)
    assert d["mode"] == ref["mode"] and d["input"] == ref["input"]
    assert sha256(transform((BASE / "score_path.py").read_bytes())).hexdigest() == d["source"]
    groups = {"v_only", "no_v_limit", "s8_1024", "s8_exact_v", "s8_no_v_limit"}
    for arm in ("v", "s8"):
        groups.update(f"{arm}_first_{j}" for j in PREFIXES)
        groups.update(f"{arm}_scale_{j}" for j in FACTORS)
    cases = []
    for a, b in zip(d["rows"], ref["rows"], strict=True):
        assert all(a[k] == b[k] for k in ("rank", "layer", "reference", "rows", "fallback", "clip_v"))
        assert set(a["score"]) == groups
        for key in ("v_only", "no_v_limit", "s8_1024"):
            assert all(math.isclose(i, j, rel_tol=2e-6) for i, j in zip(
                a["score"][key], b["score"][key], strict=True
            )), (a["rank"], a["layer"], key)
        assert len({z[1] for z in a["score"].values()}) == 1
        for u, v in a["score"].values():
            assert math.isfinite(u + v) and v > 0 and u >= 0
        prefix = [a["prefix"][str(i)] for i in PREFIXES]
        assert prefix == sorted(prefix) and 0 <= prefix[0] <= prefix[-1] <= a["clip_v"]
        assert all(a["prefix"][str(j)] <= 256 * j for j in PREFIXES)
        assert 0 <= a["wide"]["4"] <= a["wide"]["2"] <= a["clip_v"]
        if (a["rank"], a["layer"]) in ((0, 6), (1, 36)):
            cases.append({k: a[k] for k in ("rank", "layer", "prefix", "wide", "clip_v")} |
                         {"relative": combine([a], "score")})
    return {
        "relative": combine(d["rows"], "score"),
        "prefix": {k: sum(t["prefix"][k] for t in d["rows"]) for k in d["rows"][0]["prefix"]},
        "wide": {k: sum(t["wide"][k] for t in d["rows"]) for k in d["rows"][0]["wide"]},
        "clip_v": sum(t["clip_v"] for t in d["rows"]), "detail": cases,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "stress"), action="append")
    parser.add_argument("--folder", type=Path, default=HOME)
    a = parser.parse_args()
    for mode in a.part or ("all", "stress"):
        result = verified(load(a.folder / f"pre_{mode}.json"), load(a.folder / f"{mode}.json"))
        print(json.dumps(result, allow_nan=False, indent=2))
