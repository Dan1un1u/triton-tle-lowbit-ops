"""Check a fixed development-based V rule, independent of rank scheduling."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from prefix_audit import verified
from score_path_audit import BASE, HOME, load, combine
from value_control import DEVELOPMENT, updated


def data(doc, pre, score):
    verified(pre, score)
    article = load(BASE / "diagnostics" / "boundary" / "articles.json")
    live = load(BASE / "diagnostics" / "boundary" / "peak.json")
    assert article["config"]["capture"] == DEVELOPMENT != doc["input"]
    assert doc["input"] == score["input"] == live["config"]["capture"]
    assert doc["source"] == sha256(updated()).hexdigest()
    assert doc["mode"] == score["mode"]
    first = {(r["rank"], r["layer"]): r["qkv"] for r in article["records"]}
    second = {(r["rank"], r["layer"]): r["qkv"] for r in live["records"]}
    choices = ("dev", "joint", "limit2", "old2")
    fields = {"v_only", "no_v_limit", "s8_1024", "s8_no_v_limit", "s8_exact_v"}
    fields.update(k + "_" + m for k in ("v", "s8") for m in choices)
    measures = {}
    rows = doc["rows"]
    for r, prev in zip(rows, pre["rows"], strict=True):
        assert all(r[k] == prev[k] for k in ("reference", "rank", "layer", "rows", "clip_v", "fallback"))
        key = r["rank"], r["layer"]
        update = r["adjustments"]
        assert update["dev"] == first[key][2] != second[key][2]
        assert update["dev_baseline"] == first[key][4]
        assert update["before"] == second[key][4]
        assert 0 <= update["different"] <= 256
        assert (update["different"] > 0) == (first[key][4] != second[key][4])
        assert len(update["after"]) == 64
        assert (update["after"] != update["before"]) == (update["raised"] != 0)
        assert 0 <= update["init"] <= update["raised"] <= 256
        assert set(r["score"]) == fields
        assert len({z[1] for z in r["score"].values()}) == 1
        for u, v in r["score"].values():
            assert math.isfinite(u + v) and v > 0 and u >= 0
        for left, right in [
            *[(k, k) for k in fields.intersection(prev["score"])],
            ("v_old2", "v_scale_2"), ("s8_old2", "s8_scale_2"),
        ]:
            assert all(math.isclose(i, j, rel_tol=2e-6) for i, j in zip(
                r["score"][left], prev["score"][right], strict=True
            )), (key, left, right)
        clips = r["saturation"]
        assert 0 <= clips["joint"] <= clips["limit2"] <= r["clip_v"]
        assert clips["old2"] == prev["wide"]["2"] <= clips["limit2"]
        assert clips["joint"] <= clips["dev"] <= 32768 * 256
        if key in ((0, 6), (1, 36)):
            measures[str(key)] = dict(relative=combine([r], "score"), stats=update, sat=clips)
    return dict(
        relative=combine(rows, "score"),
        per_column={k: sum(r["adjustments"][k] for r in rows) for k in ("different", "raised", "init")},
        saturated={k: sum(r["saturation"][k] for r in rows) for k in choices},
        groups=len(rows), lower_than_current={
            k: sum(r["score"][k][0] < r["score"]["s8_1024"][0] for r in rows)
            for k in ("s8_dev", "s8_joint", "s8_limit2", "s8_old2")},
        details=measures,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep checks enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", default=HOME, type=Path)
    cli.add_argument("--part", choices=("all", "stress"), action="append")
    a = cli.parse_args()
    for mode in a.part or ("all", "stress"):
        row = data(*[load(a.folder / f"{p}{mode}.json") for p in ("value_", "pre_", "")])
        print(json.dumps(row, allow_nan=False, indent=2))
