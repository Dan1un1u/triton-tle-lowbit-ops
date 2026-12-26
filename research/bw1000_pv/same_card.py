"""Compare two released candidates only when the original four-arm controls agree.

Reuse stage.analyze on the matched rows. Inference runs are separate, so only
the per-question score contrast is interpretable as a change in behavior.
For attribution of speed use the controlled graph experiments and traces.
"""

import argparse
import json
from pathlib import Path

from stage import analyze

ROOT = Path(__file__).resolve().parent / "evidence"


def compare(a, b):
    def align(x):
        controls = {item["arm"]: item for item in x["receipts"]}
        trial = controls.pop("pv")
        assert set(controls) == {"bf16", "native", "frozen"}
        assert trial["graphs"] == 384 * 127 and trial["forced_tokens"] == 0
        assert trial["dispatches"] == 384 * sum(map(len, trial["coverage"].values()))
        assert {q["board"] for q in x["receipts"]} == {trial["board"]}
        return trial, controls

    cand, left = align(a)
    previous, right = align(b)
    assert left == right and cand["trace_digest"] != previous["trace_digest"]
    for k in ("board", "shards", "lengths", "sampling", "cases", "graph_mode", "capture"):
        assert cand[k] == previous[k], k
    joined = []
    for p, q in zip(a["rows"], b["rows"], strict=True):
        assert p["meta"] == q["meta"]
        assert all(p["values"][arm] == q["values"][arm] for arm in left)
        joined.append(dict(meta=p["meta"], values=dict(p["values"], frozen=q["values"]["pv"])))
    contrast = analyze(dict(rows=joined))["paired"]["pv_vs_frozen"]
    return dict(
        candidate=cand["policy"],
        comparison=previous["policy"],
        n=len(joined),
        board=cand["board"],
        inputs=cand["cases"],
        candidate_digest=cand["trace_digest"],
        comparison_digest=previous["trace_digest"],
        **contrast,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("against", nargs="+", type=int)
    p.add_argument("--variant", type=int, default=1017)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")

    def get(variant):
        return json.loads((ROOT / f"natural-{variant}-pairs.json").read_bytes())

    x = get(a.variant)
    print(
        json.dumps(
            {str(v): compare(x, get(v)) for v in a.against}, ensure_ascii=False, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
