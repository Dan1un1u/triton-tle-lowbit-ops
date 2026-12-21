"""Recheck CPU K saturation and Q folding against the archived C8 score panel."""

import argparse
import json
import math
from pathlib import Path

from score_path_audit import HOME, BASE, combine, digest, load, validate


TAGS = ("stock", "dev", "raised", "reserve")
NAMES = {t + s for t in TAGS for s in ("_k", "_qk", "_quant", "_cache")}
CHANGES = {t + s for t in TAGS for s in ("_fold", "_format")}
CONTROLS = {"stock_k": "k_only", "stock_qk": "qk", "stock_cache": "s8_1024"}


def check(book):
    mode = book["mode"]
    assert mode in ("stress", "all")
    score = load(HOME / f"{mode}.json")
    validate(score)
    assert book["input"] == score["input"]
    assert book["source"] == digest(BASE / "key_probe.py")
    rows = book["rows"]
    for x, s in zip(rows, score["rows"], strict=True):
        assert all(x[k] == s[k] for k in ("reference", "layer", "rank", "rows", "measured", "fallback"))
        assert set(x["score"]) == NAMES | {"stock_unbounded"}
        assert set(x["changes"]) == CHANGES | {"clip"}
        assert len(x["dev"]) == 64
        for key, ctl in CONTROLS.items():
            assert x["score"][key] == s["score"][ctl]
        assert len(x["heads"]) == 2
        for a, b in list(x["score"].values()) + list(x["changes"].values()) + x["heads"]:
            assert 0 <= a and b > 0 and math.isfinite(a + b)
        assert len({b for a, b in x["score"].values()}) == 1
        qmax = s["rows"] * 16 * 128
        assert 0 <= x["q_mismatch"] <= qmax
        assert x["k_mismatch"] == 0
        assert x["s8_clipped"]["stock"] == s["clipped"]["1024"]
        for col, maximum in (("k_clipped", 32768 * 256), ("s8_clipped", x["measured"])):
            assert set(x[col]) == set(TAGS)
            assert all(0 <= v <= maximum for v in x[col].values())
        c = x["k_clipped"]
        assert c["raised"] <= min(c["stock"], c["dev"])
        assert c["reserve"] <= c["dev"]
    return summarize(rows)


def summarize(rows):
    def counts(column):
        return {tag: sum(e[column][tag] for e in rows) for tag in TAGS}

    improved = {
        n: sum(x["score"]["dev_" + n][0] < x["score"]["stock_" + n][0] for x in rows)
        for n in ("k", "qk", "quant", "cache")
    }
    return {
        "cases": len(rows),
        "q_mismatch": sum(x["q_mismatch"] for x in rows),
        "k_codes": len(rows) * 32768 * 256,
        "measured": sum(x["measured"] for x in rows),
        "k_saturation": counts("k_clipped"),
        "score_saturation": counts("s8_clipped"),
        "dev_lower": improved,
        "errors": combine(rows, "score"),
        "changes": combine(rows, "changes"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HOME)
    out = parser.parse_args().folder
    docs = {k: load(out / f"key_{k}.json") for k in ("all", "stress")}
    results = {k: check(v) for k, v in docs.items()}
    entries = {(x["rank"], x["layer"]): x for x in docs["all"]["rows"]}
    for row in docs["stress"]["rows"]:
        ix = row["rank"], row["layer"]
        ref = entries[ix]
        assert all(ref[k] == row[k] for k in ("dev", "k_clipped", "reference"))
        # Same full K data, different reduction orders in the 4- and 6-thread
        # FP64 sums. Device integer codes and all counts stay exact.
        for first, second in zip(ref["heads"], row["heads"], strict=True):
            for a, b in zip(first, second, strict=True):
                assert abs(a - b) <= 4 * max(math.ulp(a), math.ulp(b))
        results[f"r{ix[0]}_l{ix[1]}"] = summarize([row])
    print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all validation checks")
    main()
