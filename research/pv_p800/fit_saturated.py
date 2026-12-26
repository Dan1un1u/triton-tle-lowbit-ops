"""Regenerate policy 32. Use only the seven calibration sequences, never QA.

Keep a single window per KV group. Maximize length subject to the published
layer and group budgets. Resolve ties by minimizing the largest fraction of
either squared budget, to 2^-12. Remove layers with only two panels.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

from peak_envelope import CRITERIA, BASE, TRAIN, audit_plan, load, optimum


def longest(cost, head, rows, counts):
    """One shared limit on both normalized energy constraints."""
    assert cost.shape == head.shape and cost.shape[:2] == (4, len(counts))
    eligible = (rows.min(0) >= CRITERIA["rows"])[:, None] | (np.asarray(counts) == 0)[None, :]
    peak = head.max(-1)

    def solve(limit):
        return optimum(counts, cost / limit, eligible & (peak <= limit))

    best, take = solve(1.)
    if best <= 2:
        return 0, (0,) * 4, 0.
    lo, hi = 0., 1.
    for _ in range(12):
        mid = (lo + hi) / 2
        n, idx = solve(mid)
        if n == best:
            hi, take = mid, idx
        else:
            assert n < best
            lo = mid
    return best, take, hi


def plan(data):
    choices, n, energy, loss = data
    layer = loss / (energy.sum(1)[:, None, None] * CRITERIA["layer"]**2)
    head = loss / (np.maximum(1.e-20, energy[:, :, None]) * CRITERIA["head"]**2)
    panels, pick, upper = longest(layer.transpose(1, 2, 0), head.transpose(1, 2, 0),
                                   n, [width for _, width in choices])
    words = []
    for i in pick:
        start, width = choices[i]
        assert 1 <= start <= 64 and 0 <= width <= 63
        words.append(((start - 1) << 6) | width)
    return dict(words=words, active=panels, risk_upper=upper)


def solve_all(root, envelope):
    doc = json.loads(envelope.read_bytes())
    assert doc["criteria"] == CRITERIA and doc["training"] == list(TRAIN)
    data, hashes = load(root / "g192", TRAIN)
    assert hashes == doc["source"]["192"]
    items = [data[i] for i in range(96)]
    opts = [plan(x) for x in items]
    assert [v["active"] for v in opts] == [x["panels"] if x["panels"] > 2 else 0
                                         for x in doc["fit"]["alt"]["items"]]
    table = tuple(tuple(a | (b << 12) for a, b in zip(opts[j]["words"], opts[48+j]["words"]))
                  for j in range(48))
    audit = audit_plan(items, table)
    assert audit["training_violations"] == 0
    return dict(source=sha256(envelope.read_bytes()).hexdigest(), policy=32, target=192, plan=table,
                panels=sum(o["active"] for o in opts), active=[o["active"] for o in opts],
                worst_fraction=[o["risk_upper"] for o in opts], audit=audit)


def emit(data):
    return "    32: (\n" + "".join(f"        {r},\n" for r in data["plan"]) + "    ),\n"


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--emit", action="store_true", help="Print the table for code review")
    args = p.parse_args()
    result = solve_all(args.root, args.evidence / "peak_envelope.json")
    if args.emit:
        print(emit(result), end="")
    else:
        assert result["plan"] == runpy.run_path(str(BASE))["ADDITIONAL"][32]
        print(result["panels"], result["audit"]["overall"], result["audit"]["max_layer"],
              result["audit"]["max_head"])
        out = args.evidence / "fit192.json"
        out.write_bytes((json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n").encode())
