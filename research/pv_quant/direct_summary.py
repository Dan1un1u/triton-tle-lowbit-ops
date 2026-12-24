"""Read server results, enforce graph/dispatch checks and export only summary data."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from pv_policy import CONTEXTS, resolve

ARMS = ("frozen", "full_select", "full_direct", "full_center")
SIGNED_ARMS = (
    "full_select",
    "full_direct",
    "full_center",
    "full_direct127",
    "full_center127",
)
BLOCK_ARMS = [
    "full_select",
    "full_dyn127",
    "full_center127",
    "full_block127",
    "full_block255",
]
TIMES = ("prefill_s", "decode_s", "wall_s")


def read(
    path, native, timed, reverse=False, *, signed=False, block=False, graph_probe=False
):
    signed = signed or block
    r = json.loads((Path(path) / "requests.json").read_text())
    assert (
        r["completed"]
        and r["arm"] == "w8a8"
        and r["effective_graph"] == "FULL_DECODE_ONLY"
    )
    assert (r["input_tokens"], r["output_tokens"]) == (32768, 128)
    o = r["options"]
    assert o["model"] == "/models/int8" and r["quantized_backend"] == "ixformer"
    assert (
        o["tensor_parallel_size"],
        o["block_size"],
        o["max_num_batched_tokens"],
    ) == (2, 128, 8192)
    assert (
        not o["enable_prefix_caching"]
        and o["max_num_seqs"] == 1
        and not o["enforce_eager"]
    )
    assert r["portable"] == (not native)
    if native:
        assert r["attention"] == "prefill-decode"
    if timed:
        if not native and not graph_probe:
            assert r["order_design"] == ("williams5" if signed else "williams4")
    else:
        assert r["forced_tokens"] == 0
    arms = ("w8a8",) if native else ARMS
    count = 8 if timed else 32
    if signed:
        assert not native and not reverse
        arms = BLOCK_ARMS if block else SIGNED_ARMS
        count = 10 if timed else 16
        if graph_probe:
            assert block and timed
            count = 3
    rows = {a: [] for a in arms}
    seen = {}
    for i, row in enumerate(r["samples"]):
        a = row.get("arm", "w8a8")
        assert a in rows
        case = i // len(arms)
        assert len(rows[a]) == case
        if graph_probe:
            assert a == (arms if case % 2 == 0 else arms[::-1])[i % len(arms)]
        elif timed and signed:
            order = [arms[(j + case) % 5] for j in (0, 1, 4, 2, 3)]
            assert a == (order if case < 5 else order[::-1])[i % 5]
        elif timed and not native:
            order = (ARMS[0], *ARMS[:0:-1]) if reverse else ARMS
            assert a == order[((0, 1, 3, 2)[i % 4] + case) % 4]
        assert sorted(w["rank"] for w in row["workers"]) == [0, 1]
        for w in row["workers"]:
            assert w["graph_replays"] == 127
            if native:
                continue
            p = w["pv_trial"]
            assert p["arm"] == a and p["static_calls"] == 0
            if block:
                assert p["block_fits"] == (47 if a.startswith("full_block") else 0)
                assert set(w["prefill_domain_guard"]) == set(map(str, CONTEXTS))
                assert all(
                    x["calls"] == 48 and x["tiles"] == 256 * 48
                    for x in w["prefill_domain_guard"].values()
                )
            assert p["direct"]["writes_per_layer"] == (
                [4, 127] if a in SIGNED_ARMS[1:] else [0, 0]
            )
            assert (p["direct"]["nonzero"] > 0) == a.startswith("full_center")
            if a != "frozen":
                assert (
                    p["calls"]
                    == p["verified_layer_names"]
                    == {str(n): 48 for n in CONTEXTS}
                )
                assert p["physical"] == Counter(
                    f"{resolve(a[5:], l, n)}_{n}" for l in range(48) for n in CONTEXTS
                )
            assert all(
                z["rerun_tiles"] == 0 for z in w["prefill_domain_guard"].values()
            )
        if timed:
            assert row["output_token_sha256"] == r["output_token_sha256"]
            rows[a].append([row[k] for k in TIMES])
        else:
            assert case == row["case"]
            assert (
                seen.setdefault(case, row["input_token_sha256"])
                == row["input_token_sha256"]
            )
            x = row["retrieval"]
            assert sum(x["ordered"]) == x["correct"] and len(x["ordered"]) == 8
            assert x["exact"] == (x["gold"] == x["predicted"])
            rows[a].append([x["correct"], int(x["exact"]), x["retrieved"]])
    assert all(len(samples) == count for samples in rows.values())
    if timed:
        return {
            "rows": rows,
            "medians": {a: [median(x) for x in zip(*s)] for a, s in rows.items()},
            "trajectory": [r["input_token_sha256"], r["output_token_sha256"]],
        }
    assert len(set(seen.values())) == count
    return {
        "start": r["recall_start"],
        "inputs": hashlib.sha256(json.dumps(seen, sort_keys=True).encode()).hexdigest(),
        "rows": rows,
    }


def screen(a, b):
    def parse(path):
        return [
            json.loads(x)
            for x in Path(path).read_text().splitlines()
            if x.startswith("{")
        ]

    x, y = parse(a), parse(b)
    key = lambda t: (t["n"], t["rank"], t["layer"])
    exp = {
        (n, r, l)
        for n in CONTEXTS[1:]
        for r in range(2)
        for l in range(48)
        if resolve("select", l, n) != "fast"
    }
    assert len(x) == len(y) == len(exp) and set(map(key, x)) == exp
    for u, v in zip(x, y):
        assert key(u) == key(v)
        for arm in "BC":
            for m, n in zip(u["metrics"][arm], v["metrics"][arm]):
                assert math.isclose(m, n, abs_tol=1e-7, rel_tol=1e-5)
        u["metrics"].update(v["metrics"])
    return x


def combine(rows, methods="ABCUH"):
    data = {}
    for n in CONTEXTS[1:]:
        sub = [t["metrics"] for t in rows if t["n"] == n]
        stats = {}
        for arm in methods:
            s = [sum(i) for i in zip(*(r[arm] for r in sub))]
            stats[arm] = [
                math.sqrt(s[i] / s[j]) * 100 for i, j in ((0, 1), (2, 3), (4, 1))
            ]
        data[n] = {
            "percent": stats,
            "groups": len(sub),
            "center_wins": sum(r["C"][2] < r["B"][2] for r in sub),
        }
    return data


def native_repeat(paths, key):
    """Audit the first native run, kept for variability despite its legacy row label."""

    def read_trial(tag):
        return json.loads((Path(paths[tag + key]) / "requests.json").read_text())

    a, b = read_trial("first_"), read_trial("native_")
    first = a.pop("samples")
    later = b.pop("samples")
    assert a == b and a["arm"] == "w8a8" and a["quantized_backend"] == "ixformer"
    assert len(first) == len(later) == 32

    def driver(tag):
        log = Path(paths[tag + key])
        lines = log.read_text(errors="replace").splitlines()
        for rank in (0, 1):
            for phase in ("prefill", "decode"):
                assert any(
                    f"Worker_TP{rank} " in line
                    and f"FLAGOS_T150_PAGED {phase} ixFormer torch.bfloat16" in line
                    for line in lines
                )
        return (log.parent / "repo/qwen3_int8/bench_vllm_graph_32k.py").read_text()

    assert driver("first_ix_").replace(
        'sample["arm"]="bf16"', 'sample["arm"]=report["arm"]'
    ) == driver("ix_")
    rows = []
    same = 0
    same_ordered = 0
    for i, (x, y) in enumerate(zip(first, later)):
        assert x["case"] == y["case"] == i and x["arm"] == "bf16" and y["arm"] == "w8a8"
        assert x["input_token_sha256"] == y["input_token_sha256"]
        assert sorted(w["rank"] for w in x["workers"]) == [0, 1] and all(
            w["graph_replays"] == 127 for w in x["workers"]
        )
        same += int(x["output_token_sha256"] == y["output_token_sha256"])
        t = x["retrieval"]
        assert t["gold"] == y["retrieval"]["gold"]
        same_ordered += int(t["ordered"] == y["retrieval"]["ordered"])
        rows.append([t["correct"], int(t["exact"]), t["retrieved"]])
    return {"rows": rows, "same_output": same, "same_ordered_flags": same_ordered}


def aggregate(paths):
    result = {"paths": paths}
    for key in ("timing", "hold7", "hold8"):
        native = read(paths["native_" + key], True, key == "timing")
        local = read(paths[key], False, key == "timing")
        for field in ("trajectory",) if key == "timing" else ("start", "inputs"):
            assert local[field] == native[field]
        local["rows"].update(native["rows"])
        if key == "timing":
            local["medians"].update(native["medians"])
        else:
            assert local["start"] == (216 if key == "hold7" else 248)
        result[key] = local
    if any(key.startswith("first_") for key in paths):
        result["first_native"] = {
            key: native_repeat(paths, key) for key in ("hold7", "hold8")
        }
    repeat = read(paths["repeat"], False, True, True)
    assert repeat["trajectory"] == result["timing"]["trajectory"]
    result["repeat"] = repeat
    result["totals"] = {
        a: [
            sum(x)
            for x in zip(*(result["hold7"]["rows"][a] + result["hold8"]["rows"][a]))
        ]
        for a in (*ARMS, "w8a8")
    }
    records = screen(paths["records"], paths["res1"])
    source = screen(paths["source"], paths["res2"])
    result["screen"] = {
        k: combine(v)
        for k, v in (
            ("records", records),
            ("source", source),
            ("pooled", records + source),
        )
    }
    for name in ("check1", "check2", "writer"):
        result[name] = [
            json.loads(l)
            for l in Path(paths[name]).read_text().splitlines()
            if l.startswith("{")
        ]
    for name in ("check1", "check2"):
        assert len(result[name]) == 12 and all(
            x["contract"] < 0.01 and x["decode_l2"] < 0.01 for x in result[name]
        )
    assert len(result["writer"]) == 4
    for tag in ("timing", "hold7", "hold8"):
        log = Path(paths["ix_" + tag]).read_text(errors="replace")
        assert "FLAGOS_T150_IXFORMER W8A8" in log
        for phase in ("prefill", "decode"):
            for rank in (0, 1):
                assert any(
                    f"Worker_TP{rank} " in line
                    and f"FLAGOS_T150_PAGED {phase} ixFormer torch.bfloat16" in line
                    for line in log.splitlines()
                )

    return result


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            aggregate(json.loads(Path(sys.argv[1]).read_text())), allow_nan=False
        )
    )
