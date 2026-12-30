"""Paired uncertainty on the three-arm 32K experiment. Requires numpy."""

import json
import sys
from pathlib import Path

import numpy as np

from stage_audit import ARMS, COUNTS, TIMES

N = 20000


def interval(v):
    return [float(t) for t in np.percentile(v, [2.5, 97.5])]


def analyze(rows):
    # The six boards are fixed. Bootstrap whole prompts in board/task strata.
    assert len(rows) == 384
    assert len({r["values"]["block"]["input_hash"] for r in rows}) == len(rows)
    for r in rows:
        assert len({r["values"][a]["input_hash"] for a in ARMS}) == 1
        assert len({r["values"][a]["domain"] for a in ARMS}) == 1
    rng = np.random.default_rng(261226)
    domain = np.array([r["values"]["block"]["domain"] for r in rows])
    board = np.array([r.get("shard", r["board"]) for r in rows])
    idx = {}
    for d, n in COUNTS.items():
        groups = [np.flatnonzero((domain == d) & (board == b)) for b in range(6)]
        assert all(len(g) == n for g in groups)
        idx[d] = np.hstack([rng.choice(g, (N, n)) for g in groups])
    idx["all"] = np.hstack(list(idx.values()))
    stats = {
        "n": len(rows),
        "speed": {},
        "quality": {},
        "paired": {},
        "boards": {},
        "reruns": sum(r["values"]["block"]["reruns"] for r in rows),
    }

    def series(arm, k):
        return np.array([float(r["values"][arm].get(k, np.nan)) for r in rows])

    for arm in ARMS:
        stats["speed"][arm] = {}
        for k in TIMES:
            x = series(arm, k)
            assert np.all(np.isfinite(x) & (x > 0))
            stats["speed"][arm][k] = {
                "mean": float(x.mean()),
                "p50": float(np.median(x)),
                "p95": float(np.percentile(x, 95)),
            }
        stats["quality"][arm] = {}
        for d in idx:
            use = domain == d if d != "all" else np.ones(len(domain), bool)
            hits = series(arm, "correct")[use]
            assert set(hits) <= {0.0, 1.0}
            rec = {
                "n": len(hits),
                "hits": int(hits.sum()),
                "em": float(hits.mean()),
                "no_end": int((series(arm, "response_tokens")[use] == 128).sum()),
            }
            if d != "all":
                key = "fields" if d == "lookup" else "token_f1"
                rec[key] = float(series(arm, key)[use].mean())
            stats["quality"][arm][d] = rec
        stats["quality"][arm]["macro_em"] = (
            sum(stats["quality"][arm][d]["em"] for d in COUNTS) / 3
        )
    for base, cand in [("bf16", "block"), ("native", "block"), ("bf16", "native")]:
        name = cand + "_vs_" + base
        pair = stats["paired"][name] = {"speed": {}, "quality": {}}
        for k in TIMES[:3]:
            x, y = series(base, k), series(cand, k)
            ci = interval(x[idx["all"]].sum(axis=1) / y[idx["all"]].sum(axis=1))
            pair["speed"][k] = {
                "ratio": float(x.sum() / y.sum()),
                "ci": ci,
                "p50_ratio": float(np.median(x) / np.median(y)),
                "wins": int((x > y).sum()),
                "avg_saved_ms": float(1000 * (x - y).mean()),
            }
        stats["boards"][name] = [
            {
                "board": rows[int(np.flatnonzero(board == b)[0])]["board"],
                "order": rows[int(np.flatnonzero(board == b)[0])]["order"],
                "ratio": float(x[board == b].mean() / y[board == b].mean()),
                "baseline": float(x[board == b].mean()),
                "candidate": float(y[board == b].mean()),
            }
            for b in range(6)
        ]
        for d, s in idx.items():
            mask = domain == d if d != "all" else np.ones(len(domain), bool)
            diff = series(cand, "correct") - series(base, "correct")
            paired = {
                "delta": float(diff[mask].mean()),
                "ci": interval(diff[s].mean(axis=1)),
                "won": int((diff[mask] > 0).sum()),
                "lost": int((diff[mask] < 0).sum()),
            }
            if d != "all":
                key = "fields" if d == "lookup" else "token_f1"
                delta = series(cand, key) - series(base, key)
                paired[key] = {
                    "delta": float(delta[mask].mean()),
                    "ci": interval(delta[s].mean(axis=1)),
                }
            pair["quality"][d] = paired
        diffs = [diff[idx[d]].mean(axis=1) for d in COUNTS]
        pair["quality"]["macro_em"] = {
            "delta": stats["quality"][cand]["macro_em"]
            - stats["quality"][base]["macro_em"],
            "ci": interval(np.mean(diffs, axis=0)),
        }
    return stats


if __name__ == "__main__":
    assert __debug__
    print(
        json.dumps(
            analyze(json.loads(Path(sys.argv[1]).read_bytes())),
            indent=2,
            allow_nan=False,
        )
    )
