"""Produce compact evidence without exporting activations, prompts, model data or answers."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from pv_policy import CONTEXTS, resolve

EXPECTED = {"full_ak": "k", "full_av": "v", "full_akv": "kv"}


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.startswith("{")
    ]


def aggregate(screen):
    rows = screen["cases"]
    assert {(r["rank"], r["lid"]) for r in rows} == {
        (rank, l) for rank in range(2) for l in range(48)
    }
    assert len(rows) == 96 and all(r["n"] == screen["n"] for r in rows)
    norm = sum(r["norm"] for r in rows)
    rel = {
        k: 100 * math.sqrt(sum(r["errors"][k] for r in rows) / norm)
        for k in rows[0]["errors"]
    }
    clip = {
        name: [100 * sum(r["clip"][name][i] for r in rows) / 96 for i in range(2)]
        for name in rows[0]["clip"]
    }
    wins = {
        k: sum(r["errors"][k] < r["errors"]["dynamic"] for r in rows)
        for k in ("ascend_K", "ascend_V", "ascend_KV")
    }
    return {
        "percent": rel,
        "clipped_percent": clip,
        "better_than_dynamic": wins,
        "head_distance": screen["head_dist"],
    }


def collect(path, both, timing=False, vonly=False):
    data = json.loads(Path(path).read_text())
    assert data["completed"] and data["effective_graph"] == "FULL_DECODE_ONLY"
    assert data["options"]["tensor_parallel_size"] == 2
    if timing:
        assert both and data["order_design"] == "williams4"
    else:
        assert data["forced_tokens"] == 0
    assert data["options"]["max_num_batched_tokens"] == 8192
    arms = {"frozen", "full_select", "full_ak", "full_akv"}
    if vonly:
        assert both
        arms = {"frozen", "full_av"}
        if timing:
            arms.update(("full_select", "full_akv"))
    if not both:
        arms.add("full_av")
    samples = {a: {} for a in sorted(arms)}
    cases = {}
    for row in data["samples"]:
        a = row["arm"]
        i = row["round"] // len(arms) if timing else row["case"]
        assert a in arms and i not in samples[a]
        if not timing:
            assert (
                cases.setdefault(i, row["input_token_sha256"])
                == row["input_token_sha256"]
            )
        assert sorted(w["rank"] for w in row["workers"]) == [0, 1]
        for worker in row["workers"]:
            x = worker["pv_trial"]
            assert worker["graph_replays"] == 127 and x["arm"] == a
            assert all(
                p["rerun_tiles"] == 0 for p in worker["prefill_domain_guard"].values()
            )
            if a != "frozen":
                assert x["calls"] == {str(n): 48 for n in CONTEXTS}
                assert x["physical"] == Counter(
                    f"{resolve('select', l, n)}_{n}"
                    for l in range(48)
                    for n in CONTEXTS
                )
            assert x["static_calls"] == (192 if a in EXPECTED else 0)
            if both:
                assert x["decode_static_per_layer"] == [
                    127 * int(c in EXPECTED.get(a, "")) for c in "kv"
                ]
        if timing:
            samples[a][i] = [row[k] for k in ("prefill_s", "decode_s", "wall_s")]
            continue
        r = row["retrieval"]
        samples[a][i] = [r["correct"], int(r["exact"]), r["retrieved"]]
    if timing:
        assert all(sorted(t) == list(range(4)) for t in samples.values())
        return {"rows": samples, "medians": data["arm_medians"]}
    for a in arms:
        assert sorted(samples[a]) == list(range(24))
    totals = {k: [sum(c) for c in zip(*v.values())] for k, v in samples.items()}
    return {
        "request_set": hashlib.sha256(
            json.dumps(cases, sort_keys=True).encode()
        ).hexdigest(),
        "totals": totals,
        "samples": samples,
        "both": both,
    }


if __name__ == "__main__":
    import sys

    if sys.argv[1] in ("timing", "timing_v"):
        result = collect(
            sys.argv[2], True, timing=True, vonly=sys.argv[1] == "timing_v"
        )
        print(json.dumps(result))
    elif sys.argv[1] == "recall":
        assert sys.argv[3] in ("prefill", "both", "vonly")
        print(
            json.dumps(
                collect(
                    sys.argv[2], sys.argv[3] != "prefill", vonly=sys.argv[3] == "vonly"
                )
            )
        )
    else:
        for path in sys.argv[1:]:
            result = {s["n"]: aggregate(s) for s in read_jsonl(path)}
            assert set(result) == {16384, 24576, 32768}
            print(
                json.dumps(
                    {"file": Path(path).name, "results": result}, allow_nan=False
                )
            )
