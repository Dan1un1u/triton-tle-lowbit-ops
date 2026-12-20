"""Check the same-process four-way trial and the two independent floating runs."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median

from matched_fast import D3_CENTER, D6_CENTER, PINS
from mixed_depth import plan
from summarize import pair

from policy_comparison import ORDERS

BASE = Path(__file__).resolve().parent
TIMES = ("prefill_s", "decode_s", "wall_s")
LABELS = {"frozen": "c8", "int8": "mixed", "int8-three": "three", "int8-six": "six"}
LENGTHS = (16384, 24576, 32768)
ALL = {(l, c) for l in range(48) for c in LENGTHS}
TARGET = BASE / "diagnostics" / "four" / "timing.json"


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def config(cfg, meta, native):
    assert cfg["graph"] == meta["graph"] == "FULL_DECODE_ONLY"
    assert cfg["config"]["model"] == ("/models/float" if native else "/models/int8")
    assert (
        cfg["checkpoint_index_sha256"]
        == (meta["bf16"] if native else meta)["checkpoint_index_sha256"]
    )
    assert (
        cfg["input_tokens"] == cfg["prefill_chunk"] == 32768
        and cfg["output_tokens"] == 128
    )
    assert cfg["config"]["tensor_parallel_size"] == 2 and cfg["decode_prefix"] is (
        not native
    )
    assert cfg["input_token_sha256"] == meta["input_sha256"]
    assert cfg["versions"]["vllm"] == meta["vllm"]


def timed(row, trajectory, native):
    assert row["output_token_sha256"] == trajectory
    if native:
        assert row["replays"] == [127, 127]
    else:
        assert row["decode_graph_replays"] == 127
        fixed = row["fixed_decode_workers"]
        assert sorted(w["rank"] for w in fixed) == [0, 1]
        assert 128 in {w["replaced"] for w in fixed} <= {0, 128}
    return [1000 * row[t] for t in TIMES]


def runs_native(doc, meta):
    assert doc["board"] == meta["board"] and doc["completed"]
    config(doc["config"], meta, True)
    assert doc["trajectory_sha256"] == meta["trajectory_sha256"]
    assert len(doc["samples"]) == 16
    return [timed(v, doc["trajectory_sha256"], True) for v in doc["samples"]]


def identity(mode, layer, c, digests, policy):
    if mode == "frozen":
        return digests["c8_f16" if c == 16384 else "c8_s8"]
    if c == 16384:
        return digests["pv8_16"]
    six = mode == "int8-six" or (
        mode != "int8-three" and layer in policy["layers"][str(c)]
    )
    return digests["pv8_32"] if six else PINS["three"]


def trace(mode, ctx, workers, binaries, policy):
    assert sorted(w["rank"] for w in workers) == [0, 1]
    assert sorted(w["rank"] for w in ctx) == [0, 1]
    for t in ctx:
        assert t["context_calls"] == {str(c): 48 for c in LENGTHS}
        assert t["expanded_layers"] == (48 if mode == "frozen" else 0)
        assert t["last_binaries"] == {
            str(c): identity(mode, 47, c, binaries, policy) for c in LENGTHS
        }
    for w in workers:
        assert w["mode"] == mode
        hits = w["hits"]
        seen = {(l, c) for l, c, _ in hits}
        assert len(hits) == len(seen) and seen == (set() if mode == "frozen" else ALL)
        assert all(h == identity(mode, l, c, binaries, policy) for l, c, h in hits)


def stage_proof(full):
    assert sorted(w["rank"] for w in full) == [0, 1]
    for w in full:
        assert w["prefill_candidate"] and w["fused"] and w["zero_rows"] == 32
        assert sorted(x["layer"] for x in w["checks"]) == [0, 2, 47]
        assert sorted(x["layer"] for x in w["full_checks"]) == [0, 47]
        for c in w["checks"]:
            assert (
                c["scale_delta"] == c["projection_error"] == 0
                and c["fixpipe_order_l2"] < 0.01
            )
        for c in w["full_checks"]:
            assert c["rows"] == 262144 and c["relative_l2"] < 0.01
    return {
        k: max(t[f] for w in full for t in w[k])
        for k, f in [("checks", "fixpipe_order_l2"), ("full_checks", "relative_l2")]
    }


def convert(v, meta):
    ctrl = plan()
    pv = v["pv"]
    bins = meta["binaries"]
    assert pv["depth_policy"] == ctrl
    assert pv["three_center"] == D3_CENTER and pv["center_sha256"] == D6_CENTER
    assert (
        pv["sha"] == bins["pv8_32"]
        and pv["mid_sha"] == bins["pv8_16"]
        and pv["three_sha"] == PINS["three"]
    )
    assert (
        v["completed"]
        and v["physical_board"] == meta["board"]
        and v["physical_devices"] == meta["dies"]
    )
    assert (
        v["host_modes"] == ["arg_cache"]
        and v["prefill_swiglu_arms"] == ["pipe8"]
        and pv["no_expand"]
    )
    assert pv["policy_driver"] == sha(BASE / "policy_comparison.py")
    assert pv["policy_order"] == list(map(list, ORDERS))
    assert v["selected_decode_graph"] == [
        {"rank": i, "graph": "native", "entries": 1} for i in (0, 1)
    ]
    config(v["config"], meta, False)
    gates = {LABELS[k]: stage_proof(v["full_tail_reference"][k]) for k in LABELS}
    output = {
        "gates": gates,
        "driver": pv["policy_driver"],
        "worker": pv["policy_worker"],
        "bench": pv["policy_bench"],
        "counts": {},
    }
    last = {}
    for group, n in (("warmups", 2), ("samples", 16)):
        assert len(v[group]) == n
        out = []
        for idx, block in enumerate(v[group]):
            assert tuple(block["order"]) == ORDERS[idx % 4] and set(block) == set(
                LABELS
            ) | {"order"}
            trials = {}
            for mode in block["order"]:
                row = block[mode]
                label = LABELS[mode]
                trials[label] = timed(row, meta["trajectory_sha256"], False)
                trace(mode, row["attention_dispatch"], row["pv_workers"], bins, ctrl)
                hosts, gate = row["host_workers"], row["gate_half_workers"]
                assert (
                    sorted(w["rank"] for w in hosts)
                    == sorted(w["rank"] for w in gate)
                    == [0, 1]
                )
                for w in hosts:
                    assert not w["graph_fallbacks"]
                    if w["rank"] in last:
                        assert w["graph_calls"] == last[w["rank"]] + 127
                    last[w["rank"]] = w["graph_calls"]
                assert all(
                    w["fused"]
                    and w["prefill_candidate"]
                    and not w["candidate_fallbacks"]
                    for w in gate
                )
                output["counts"][label] = output["counts"].get(label, 0) + 1
            out.append(trials)
        output[group] = out
    return output


def gains(a, b):
    d = pair(a, b)
    delta = [x - y for x, y in zip(a, b, strict=True)]
    rng = Random(20261220)
    res = sorted(median(rng.choices(delta, k=len(delta))) for _ in range(5000))
    d["ci95"] = [res[125], res[4874]]
    return d


def assemble(first, run, second):
    meta = read(BASE / "evidence" / "run.json")
    results = convert(read(run), meta)
    results["bf16"] = [runs_native(read(p), meta) for p in (first, second)]
    results["digests"] = [sha(p) for p in (first, run, second)]
    results["weights"] = [
        meta["checkpoint_index_sha256"],
        meta["bf16"]["checkpoint_index_sha256"],
    ]
    results["kernels"] = meta["binaries"] | {"three": PINS["three"]}
    results["selection"] = plan()
    results["board"] = meta["board"]
    results["input"] = meta["input_sha256"]
    results["trajectory"] = meta["trajectory_sha256"]
    return results


def verify(data):
    meta = read(BASE / "evidence" / "run.json")
    if "ordered_logs" in data:
        ranges = data["ordered_logs"]
        assert len(ranges) == 3 and all(0 < a < b for a, b in ranges)
        ordered = sorted(ranges)
        assert ordered[0][1] <= ordered[1][0] and ordered[1][1] <= ordered[2][0]
    assert data["driver"] == sha(BASE / "policy_comparison.py")
    assert data["selection"] == plan()
    assert data["weights"] == [
        meta["checkpoint_index_sha256"],
        meta["bf16"]["checkpoint_index_sha256"],
    ]
    assert data["board"] == meta["board"] and data["input"] == meta["input_sha256"]
    assert data["trajectory"] == meta["trajectory_sha256"]
    assert data["kernels"] == meta["binaries"] | {"three": PINS["three"]}
    assert set(data["counts"]) == set(LABELS.values()) == set(data["gates"])
    assert all(n == 18 for n in data["counts"].values())
    assert all(0 <= v < 0.01 for row in data["gates"].values() for v in row.values())
    for group, n in (("warmups", 2), ("samples", 16)):
        assert len(data[group]) == n
        for i, row in enumerate(data[group]):
            assert list(row) == [LABELS[t] for t in ORDERS[i % 4]]
            assert all(
                0 < a < ms and 0 < b < ms and ms >= a + b - 0.1
                for a, b, ms in row.values()
            )
    mixed = data["samples"]
    base = data["bf16"]
    assert len(base) == 2 and all(len(run) == 16 for run in base)
    report = {}
    for j, k in enumerate(("prefill", "decode", "wall")):
        x = {arm: [v[arm][j] for v in mixed] for arm in LABELS.values()}
        bf = [median(v[j] for v in h) for h in base]
        pooled = median(v[j] for h in base for v in h)
        report[k] = {
            "native_runs": bf,
            "native_pooled": pooled,
            "vs_native": {n: pooled / median(values) for n, values in x.items()},
            "vs_c8": {n: gains(x["c8"], x[n]) for n in ("mixed", "six", "three")},
            "mixed_vs_six": gains(x["six"], x["mixed"]),
            "mixed_vs_three": gains(x["three"], x["mixed"]),
        }
    if "ordered_logs" in data:
        # Columns are native 1, W8A8, native 2. Derive actual execution order from host logs.
        report["wall"]["process_order"] = [
            name
            for _, name in sorted(
                zip(data["ordered_logs"], ("bf16-1", "w8a8", "bf16-2"), strict=True)
            )
        ]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", metavar=("NATIVE1", "RUN", "NATIVE2"), nargs=3, type=Path)
    p.add_argument("--file", type=Path, default=TARGET)
    a = p.parse_args()
    if a.build:
        results = assemble(*a.build)
        verify(results)
        a.file.parent.mkdir(parents=True, exist_ok=True)
        with a.file.open("x", encoding="utf8", newline="\n") as fd:
            fd.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(verify(read(a.file)), indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
