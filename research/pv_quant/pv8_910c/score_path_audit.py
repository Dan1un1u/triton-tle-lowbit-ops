"""Recheck the score study without access to any model text or tensors."""

import argparse
import csv
import json
import math
from pathlib import Path

from repair_stats import BASE, digest, load

HOME = BASE / "diagnostics" / "score_path"
VALUES = {
    "v_only", "no_v_limit", "k_only", "qk", "qkv", "f16", "frozen",
    "unclipped", "s8_256", "s8_512", "s8_1024", "s8_2048",
}
COMPARISONS = {
    "no_v_limit-v_only", "k_only-qk", "qk-qkv", "qkv-f16", "qkv-s8_1024",
    "unclipped-s8_1024", "frozen-s8_1024",
}


def combine(rows, name):
    out = {}
    for k in sorted(rows[0][name]):
        a = math.fsum(z[name][k][0] for z in rows)
        b = math.fsum(z[name][k][1] for z in rows)
        out[k] = math.sqrt(a / b)
    return out


def validate(d):
    mode = d["mode"]
    panel = load(BASE / "diagnostics" / "boundary" / "peak.json")
    repair = load(BASE / "diagnostics" / "repair" / "peak.json")
    assert panel["config"]["capture"] == repair["config"]["capture"] == d["input"]
    assert d["source"] == digest(BASE / "score_path.py")
    matches = {(x["rank"], x["layer"]): x for x in panel["records"]}
    guard = next(
        x["rejects"] for x in repair["records"] if x["name"] == "s8" and x["rank"] == 1
    )
    assert len(guard) == 38 and mode in ("stress", "all")
    expected = set(matches) if mode == "all" else {(0, 6), (1, 36)}
    n = 192 if mode == "all" else 8192
    if mode == "stress":
        with (BASE / "diagnostics" / "peak" / "torch.csv").open(encoding="utf8", newline="") as f:
            previous = {
                (int(r["rank"]), int(r["layer"])): r
                for r in csv.DictReader(f) if int(r["context"]) == 32768
            }
        assert set(previous) == set(matches)
    ix = [i * 8191 // (n - 1) for i in range(n)]
    rows = d["rows"]
    total = 16 * sum(24577 + i for i in ix)
    for z in rows:
        key = z["rank"], z["layer"]
        expected.remove(key)
        ref = matches[key]
        assert z["rows"] == n and z["reference"] == ref["saved"]
        if mode == "stress":
            prev = previous[key]
            assert int(prev["rows"]) == n and int(prev["heads"]) == 16
            for col, number in zip(("error", "norm"), z["score"]["frozen"], strict=True):
                assert math.isclose(number, float(prev["archive_full_sq_" + col]), rel_tol=1e-6)
        assert 0 <= z["clip_v"] <= 32768 * 2 * 128
        guard_counts = [
            sum(j % 128 == i // 64 for j in guard) if key == (1, 2) else 0 for i in ix
        ]
        assert z["fallback"] == 2 * sum(guard_counts)
        assert z["measured"] == total - 2 * sum(
            k * (24577 + i) for i, k in zip(ix, guard_counts, strict=True)
        )
        seq = [z["clipped"][str(i)] for i in (256, 512, 1024, 2048)]
        assert sorted(seq, reverse=True) == seq and 0 <= seq[-1] <= seq[0] <= total
        assert set(z["score"]) == VALUES and set(z["changes"]) == COMPARISONS
        for a, b in [*z["score"].values(), *z["changes"].values()]:
            assert 0 <= a and 0 < b and math.isfinite(a + b)
        assert len({b for a, b in z["score"].values()}) == 1
        if not seq[2]:
            assert z["changes"]["unclipped-s8_1024"][0] == 0
        if z["clip_v"] == 0:
            assert z["changes"]["no_v_limit-v_only"][0] == 0
    assert not expected
    ratio = [
        {k: v for k, v in z.items() if k in ("layer", "rank", "rows", "clip_v", "clipped")}
        | {"relative": combine([z], "score"), "changes": combine([z], "changes")}
        for z in rows
    ]
    return {
        "rows": n, "rank_layers": len(rows), "observed_scores": sum(r["measured"] for r in rows),
        "clipping": {k: sum(z["clipped"][k] for z in rows) for k in rows[0]["clipped"]},
        "relative": combine(rows, "score"), "changes": combine(rows, "changes"),
        "detail": ratio if mode == "stress" else [
            a for a in ratio if (a["rank"], a["layer"]) in ((0, 6), (1, 36))
        ],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HOME)
    opts = p.parse_args()
    print(json.dumps({m: validate(load(opts.folder / (m + ".json")))
                      for m in ("all", "stress")}, indent=2, allow_nan=False))
