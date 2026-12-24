"""Reduce replay data without exporting requests, raw tensors or weights."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph(panel, candidate):
    j = read(panel)
    assert j["completed"] and set(j["ranks"]) == {"0", "1"}
    rows = []
    for k, r in j["ranks"].items():
        for case in ("normal", "stress", "boundary"):
            for field in ("bits", "mask_bits"):
                assert len({r[case][n][field] for n in j["config"]["variants"]}) == 1
        x, y = r["times"]["var0"], r["times"][candidate]
        assert len(x) == len(y) == j["config"]["rounds"]
        rows.append(
            dict(
                rank=int(k),
                rounds=len(x),
                wins=sum(a > b for a, b in zip(x, y)),
                complete_ms={n: median(r["times"][n]) for n in j["config"]["variants"]},
                ready_ms={n: median(r["ready"][n]) for n in j["config"]["variants"]},
                pair_delta_us=median(1000 * (a - b) for a, b in zip(x, y)),
                cases_bitwise_equal=3,
                normal_l2_vs_f16=r["normal"][candidate]["error"]["l2"],
            )
        )
    return dict(
        report=sha(panel),
        board=j["config"]["board"],
        context=j["config"]["standalone_context"],
        recipes=j["config"]["variants"],
        rows=rows,
    )


def metrics(j, key):
    samples = j["samples"]
    assert len(samples) == 24
    for item in samples:
        v = item[key]
        assert v["decode_graph_replays"] == 127
        assert [x["rank"] for x in v["pv_workers"]] == [0, 1]
        assert all(len(s["hits"]) == 144 for s in v["pv_workers"])
        assert all(
            x["context_calls"] == {"16384": 48, "24576": 48, "32768": 48}
            for x in v["attention_dispatch"]
        )
    hits = [
        dict(Counter(h for i, c, h in s["hits"])) for s in samples[0][key]["pv_workers"]
    ]
    for item in samples:
        assert hits == [
            dict(Counter(h for i, c, h in s["hits"])) for s in item[key]["pv_workers"]
        ]
    return dict(
        hits=hits,
        expanded=[w["expanded_layers"] for w in samples[0][key]["attention_dispatch"]],
        medians_ms={f: median(1000 * t[key][f] for t in samples) for f in FIELDS},
        times_ms=[[round(1000 * t[key][f], 5) for f in FIELDS] for t in samples],
    )


FIELDS = ["prefill_s", "decode_s", "wall_s"]


def paired_summary(j):
    """Positive deltas mean saved time. Keep both orders and the raw observations."""
    rows = j["samples"]
    assert [r["order"] for r in rows] == [["base", "zw"], ["zw", "base"]] * 12
    result = {}
    for field in FIELDS:
        d = [1000 * (r["base"][field] - r["zw"][field]) for r in rows]
        result[field] = dict(
            wins=sum(x > 0 for x in d),
            median_saved_ms=median(d),
            base_first_ms=median(d[::2]),
            zw_first_ms=median(d[1::2]),
            order_balanced_ms=median((a + b) / 2 for a, b in zip(d[::2], d[1::2])),
        )
    return result


def model(path, paired):
    j = read(path)
    assert (
        j["completed"]
        and len(j["free_output"]) == 6
        and j["kv_install"] == j["kv_after"]
    )
    result = dict(
        report=sha(path), board=j["physical_board"], dies=j["physical_devices"]
    )
    if paired:
        result["config"] = j["schedule_ab"]
        b = result["config"]["board"]
        assert result["board"] == b and result["dies"] == [2 * b, 2 * b + 1]

        checks = {
            (s["rank"], r["layer"], r["context"]): r
            for s in j["pv_shadow"]
            for r in s["checks"]
        }
        assert set(checks) == {
            (r, i, c) for r in (0, 1) for i in range(48) for c in (16384, 24576, 32768)
        }
        assert all(r["paired_equal"] and r["mask_equal"] for r in checks.values())
        result["exact_tensors_and_masks"] = len(checks)
        result["changed_tensors"] = sum(
            r["peer"] == result["config"]["candidate"] for r in checks.values()
        )
        assert result["changed_tensors"] == 216
        for key in ("base", "zw"):
            result[key] = metrics(j, key)
        result["free_equal"] = sum(
            t["base"]["output_token_sha256"] == t["zw"]["output_token_sha256"]
            for t in j["free_output"]
        )
        result["paired_stats"] = paired_summary(j)
        for arm, binary in [("base", "original"), ("zw", "candidate")]:
            for rank in result[arm]["hits"]:
                assert (
                    rank[result["config"][binary]] == 108 and sum(rank.values()) == 144
                )
        assert result["free_equal"] == 6
        result["order"] = [t["order"] for t in j["samples"]]
    else:
        result["guard"] = metrics(j, "guard")
        result["free_hashes"] = [
            t["guard"]["output_token_sha256"] for t in j["free_output"]
        ]
    return result


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use assertions")
    kind = sys.argv[1]
    if kind == "graph":
        result = graph(Path(sys.argv[2]), sys.argv[3])
    elif kind == "paired":
        result = model(Path(sys.argv[2]), True)
    elif kind == "wide":
        x, y = (model(Path(p), False) for p in sys.argv[2:4])
        assert x["board"] == y["board"]
        same = sum(a == b for a, b in zip(x.pop("free_hashes"), y.pop("free_hashes")))
        result = dict(original=x, grouped=y, free_equal=same)
    else:
        raise ValueError(kind)
    print(json.dumps(result, indent=2, allow_nan=False))
