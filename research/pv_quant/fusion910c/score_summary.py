"""Recompute pooled score-handoff errors without shipping any activations."""

from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from tables import CAPTURE


def aggregate(path, development):
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = data["rows"]
    assert data["development"] == CAPTURE and (data["input"] == CAPTURE) == development
    assert data["queries"] == 48 and len(rows) == 96
    assert {(r["layer"], r["rank"]) for r in rows} == {
        (i, j) for i in range(48) for j in (0, 1)
    }
    assert data["valid"] == sum(r["valid"] for r in rows)
    for name, total in data["overall"].items():
        for key in ("norm", "error_raw", "error_full"):
            assert total[key] == sum(row["results"][name][key] for row in rows)
        for label, base in (("error_raw", "raw"), ("error_full", "int8_qk_full")):
            assert math.isclose(
                total[label + "_l2"],
                (total[label] / data["overall"][base]["norm"]) ** 0.5,
            )
    return dict(
        input=data["input"],
        source=sha256(raw).hexdigest(),
        rank_layers=len(rows),
        queries=data["queries"],
        valid=data["valid"],
        total=data["overall"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    dev, other, dest = map(Path, sys.argv[1:])
    summary = dict(development=aggregate(dev, True), external=aggregate(other, False))
    dest.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
