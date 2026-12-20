"""Reassess the separately protected and mixed layers without hiding outliers in global L2."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

import document_proof as proof


def describe(rows):
    assert rows
    errors = sorted(100 * r["l2"] for r in rows)
    p99 = sorted(100 * r["p99"] for r in rows)
    assert all(len(r["heads"]) == 16 and 0 <= r["rejects"] <= 1024 for r in rows)
    counts = Counter(r["layer"] for r in rows for v in r["heads"] if v >= proof.LIMIT)
    peak = max(rows, key=lambda r: r["l2"])
    bad_head = max(rows, key=lambda r: max(r["heads"]))
    fallback = sum(r["rejects"] for r in rows)

    def at(r):
        return [r["case"], r["rank"], r["layer"], r["context"]]

    return {
        "n": len(rows),
        "max_l2_at": at(peak),
        "global_pct": 100
        * math.sqrt(
            math.fsum(r["sq_error"] for r in rows)
            / math.fsum(r["sq_norm"] for r in rows)
        ),
        "median_pct": errors[(len(rows) - 1) // 2],
        "p99_pct": errors[math.ceil(0.99 * len(rows)) - 1],
        "max_pct": errors[-1],
        "n_ge_one": sum(r["l2"] >= proof.LIMIT for r in rows),
        "n_p99_row_ge_one": sum(r["p99"] >= proof.LIMIT for r in rows),
        "max_p99_row_pct": p99[-1],
        "max_row_pct": 100 * max(r["max_row"] for r in rows),
        "max_head_pct": 100 * max(bad_head["heads"]),
        "max_head_at": at(bad_head) + [bad_head["heads"].index(max(bad_head["heads"]))],
        "heads_ge_one": sum(counts.values()),
        "head_exceptions_by_layer": {str(k): n for k, n in sorted(counts.items())},
        "fallback_tiles": fallback,
        "fallback_pct": 100 * fallback / (len(rows) * 1024),
        "with_fallback": sum(r["rejects"] > 0 for r in rows),
    }


def collect(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    assert data["documents_completed"] and data["shadow_only"] and not data["samples"]
    assert len(data["document_checks"]) == proof.dataset_size(data["pv"])
    cfg = data["pv"]
    samples = []
    for i, meta in enumerate(data["document_checks"]):
        src = (path.parent / "document-evidence" / f"{i:03d}.json").read_bytes()
        x = json.loads(src)
        assert x["case"] == i and meta == {
            **proof.digest_case(x, cfg),
            "sha256": sha256(src).hexdigest(),
        }
        for w in x["proofs"]:
            samples.extend(dict(row, case=i, rank=w["rank"]) for row in w["checks"])
    result = {
        "report_sha256": sha256(raw).hexdigest(),
        "protected": cfg["float_layers"],
        "by_policy": {},
        "by_layer": {},
    }
    for is_fp, name in ((True, "protected"), (False, "mixed")):
        group = [r for r in samples if (r["layer"] in cfg["float_layers"]) == is_fp]
        result["by_policy"][name] = describe(group)
        for c in proof.CONTEXTS:
            result["by_policy"][f"{name}_{c}"] = describe(
                [r for r in group if r["context"] == c]
            )
    for i in range(proof.LAYERS):
        result["by_layer"][str(i)] = describe([r for r in samples if r["layer"] == i])
    return result


def verify(data, report, shadow):
    import guard_policy

    layers = guard_policy.checked(report["pv"])
    assert data["protected"] == layers
    length = proof.dataset_size(report["pv"])
    assert shadow["prompts"] == length
    for ctx in proof.CONTEXTS:
        ref = shadow[str(ctx)]
        a, b = [data["by_policy"][f"{k}_{ctx}"] for k in ("protected", "mixed")]
        assert (
            a["n"] == 2 * len(layers) * length
            and b["n"] == 2 * (48 - len(layers)) * length
        )
        assert a["n"] + b["n"] == ref["n"]
        assert max(a["max_pct"], b["max_pct"]) == ref["worst_pct"]
        assert max(a["max_head_pct"], b["max_head_pct"]) == ref["worst_head_pct"]
        for key, expected in (
            ("n_ge_one", "over_budget"),
            ("heads_ge_one", "heads_over_budget"),
            ("fallback_tiles", "fallback_tiles"),
        ):
            assert a[key] + b[key] == ref[expected]
    for i in range(proof.LAYERS):
        assert data["by_layer"][str(i)]["n"] == 6 * length
    for name in ("protected", "mixed"):
        subset = [data["by_policy"][f"{name}_{c}"] for c in proof.CONTEXTS]
        group = data["by_policy"][name]
        members = [
            v
            for k, v in data["by_layer"].items()
            if (int(k) in data["protected"]) == (name == "protected")
        ]
        for key in (
            "n",
            "n_ge_one",
            "n_p99_row_ge_one",
            "heads_ge_one",
            "fallback_tiles",
            "with_fallback",
        ):
            assert (
                group[key]
                == sum(x[key] for x in subset)
                == sum(x[key] for x in members)
            )
        for key in ("max_pct", "max_head_pct", "max_p99_row_pct", "max_row_pct"):
            assert (
                group[key]
                == max(x[key] for x in subset)
                == max(x[key] for x in members)
            )
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require assertions.")
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    result = collect(parser.parse_args().report)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
