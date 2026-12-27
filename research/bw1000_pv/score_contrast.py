"""Pair two independent 384-question panels for behavior only.

Validate both runs with audit_bundle first. A board change or a separately
loaded model makes these records unsuitable for a timing ablation. Require all
three controls to reproduce at the sequence and score level.
"""

import argparse
import json
from pathlib import Path

import replication
import stage


def align(current, reference):
    a, b = map(replication.check_panel, (current, reference))
    controls = ("bf16", "native", "frozen")
    assert a["pv"]["policy"] != b["pv"]["policy"]
    for arm in stage.ARMS:
        for field in (
            "cases",
            "sampling",
            "lengths",
            "graph_mode",
            "shards",
            "capture",
            "control",
            "solution",
        ):
            assert a[arm][field] == b[arm][field], (arm, field)
    paired = []
    for p, q in zip(current["rows"], reference["rows"], strict=True):
        for field in ("cases", "shard", "index", "domain", "input_hash"):
            assert p["meta"][field] == q["meta"][field], field
        for arm in stage.ARMS:
            x, y = p["values"][arm], q["values"][arm]
            if arm in controls:
                assert x["output_hash"] == y["output_hash"], (arm, p["meta"]["shard"], p["meta"]["index"])
            if x["output_hash"] == y["output_hash"]:
                assert all(
                    x.get(k) == y.get(k) for k in ("correct", "token_f1", "fields", "response_tokens")
                )
        # Reuse exactly the stage's paired estimator. The frozen slot stores
        # the other trial, only for the duration of the score calculation.
        paired.append(dict(meta=p["meta"], values=dict(p["values"], frozen=q["values"]["pv"])))
    return paired, [r["pv"]["policy"] for r in (a, b)]


def analyze(current, reference):
    paired, policies = align(current, reference)
    result = stage.analyze(dict(rows=paired))["paired"]["pv_vs_frozen"]
    return dict(
        n=len(paired),
        policies=policies,
        controls_reproduced=["bf16", "native", "frozen"],
        identical_full_128=result["identical_full_128"],
        quality=result["quality"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("current", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    records = [json.loads(path.read_bytes()) for path in (args.current, args.reference)]
    print(json.dumps(analyze(*records), indent=2, allow_nan=False))
