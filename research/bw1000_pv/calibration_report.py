"""Rank V calibration rules on non-scoring diagnostic inputs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def compute(files):
    rows = []
    tags = set()
    n = set()
    digests = {}
    for name, path in files.items():
        raw = path.read_bytes()
        data = json.loads(raw)
        assert data["complete"]
        digests[name] = hashlib.sha256(raw).hexdigest()
        assert len(data["tests"]) == 144
        n.add(data["count"])
        assert {(r["layer"], r["keys"]) for r in data["tests"]} == {
            (l, num) for l in range(48) for num in (16384, 24576, 32768)
        }
        for row in data["tests"]:
            tags.add(tuple(sorted(row["results"])))
            rows.append(dict(name=name, **row))
    assert len(set(digests.values())) == len(files)
    (tags,) = tags
    (n,) = n
    report = {}
    for tag in tags:

        def lens(row):
            return row["results"][tag]

        worst = max(rows, key=lambda r: lens(r)["l2"])
        err = [lens(r)["l2"] for r in rows]
        assert all(math.isfinite(x) for x in err)
        report[tag] = dict(
            count=len(rows),
            norm_weighted=math.sqrt(
                sum(lens(r)["l2"] ** 2 * r["norm2"] for r in rows) / sum(r["norm2"] for r in rows)
            ),
            average=mean(err),
            median=median(err),
            p95=sorted(err)[math.ceil(0.95 * len(err)) - 1],
            worst={k: worst[k] for k in ("name", "layer", "keys")},
            max_l2=max(err),
            sum_shift_heads=sum(lens(r)["shift_heads"] for r in rows),
            improved=sum(lens(r)["l2"] < r["results"]["union"]["l2"] for r in rows),
            l0=max(lens(r)["l2"] for r in rows if r["layer"] == 0),
            l45=max(lens(r)["l2"] for r in rows if r["layer"] == 45),
        )
    return dict(
        rows_per_query_head=n,
        inputs=digests,
        contract="Sampled FP32 simulation of P127 and V rounding. No expanded FP16 or wave fallback.",
        metrics=report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    for f in ("base", "squad96", "lookup277"):
        p.add_argument("--" + f, type=Path)
    opts = p.parse_args()
    files = {k: v for k, v in vars(opts).items() if k != "out" and v}
    data = compute(files)
    with opts.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    for k, r in sorted(data["metrics"].items(), key=lambda v: v[1]["max_l2"]):
        print(
            k,
            *[round(100 * r[a], 4) for a in ("max_l2", "p95", "norm_weighted", "l45")],
            r["improved"],
            r["sum_shift_heads"],
        )
