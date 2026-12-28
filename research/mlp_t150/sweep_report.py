"""Compare communication quantization and Down rounding as controlled within-track effects."""

import json
from pathlib import Path
import argparse
import math
import statistics


def track(root, tag):
    blocks = {}
    for rank in range(2):
        data = json.loads((root / f"{tag}{rank}.json").read_text())
        assert data["rank"] == rank and data["replays"] == 127
        assert len(data["pre"]) == 192
        for j, r in enumerate(data["pre"]):
            c, layer = divmod(j, 48)
            assert (r["chunk"], r["layer"]) == (c, layer) and r["pass_all"]
            assert not r["tp"]["tp_nonidentical"] and not r["routing"]["frozen_ids"]
            v = r["round_sweep"]
            assert not any(v["over"]), (
                "FP16 range exceeded, do not count this track as valid FP16"
            )
            assert len(v["lost"]) == 2
            blocks[c, layer, rank] = v
    names = list(blocks[0, 0, 0]["cases"])
    assert all(names == list(r["cases"]) for r in blocks.values())
    out = {}
    for name in names:
        a = {i: r["cases"][name] for i, r in blocks.items()}
        at = max(a, key=lambda i: a[i]["worst"])
        worst = a[at]
        case = dict(
            max_partition_l2=max(t["l2"] for t in a.values()),
            mean_partition_l2=statistics.mean(t["l2"] for t in a.values()),
            max_transport_l2=max(t["transport_l2"] for t in a.values()),
            max_transport_token=max(t["transport_worst"] for t in a.values()),
            over_1pct=sum(t["bad"] for t in a.values()),
            worst_token=worst["worst"],
            chunk_layer_token=[at[0], at[1], 4096 * at[2] + worst["row"]],
            cancellation_at_worst=[
                worst["split_cancellation"],
                worst["expert_cancellation"],
            ],
            norm_at_worst=worst["reference_norm"],
        )
        assert all(math.isfinite(v) for v in case.values() if isinstance(v, float))
        out[name] = case
    return dict(
        positions=len(blocks) * 4096,
        cases=out,
        peak=[max(t["peak"][k] for t in blocks.values()) for k in range(2)],
        lost=[sum(t["lost"][k] for t in blocks.values()) for k in range(2)],
        nonzero=[sum(t["nonzero"][k] for t in blocks.values()) for k in range(2)],
        cancellation_extrema=[
            max(t["max_cancellation"][k] for t in blocks.values()) for k in range(2)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tracks", nargs="+")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    results = {t: track(Path(__file__).parent / "evidence", t) for t in a.tracks}
    for t, rr in results.items():
        print(t, rr["positions"], rr["peak"], rr["lost"], rr["nonzero"])
        for k, r in rr["cases"].items():
            print(
                k,
                *[
                    round(100 * r[m], 6)
                    for m in ("max_partition_l2", "worst_token", "max_transport_l2")
                ],
                r["over_1pct"],
                r["chunk_layer_token"],
            )
    if a.output:
        a.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
