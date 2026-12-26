"""Change layer coverage in one engine. No new cache, model, threads or captured graph."""

import argparse
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

from schedule_audit import TIMES, TRAJECTORY, ci

PROTECTED = {"full": (), "keep0": (0,), "keep0_45": (0, 45)}
ORDER = list(itertools.permutations(PROTECTED))
KEYS = [8192, 16384, 24576, 32768]


def participant(arm):
    return 48 - len(PROTECTED[arm])


def check_sample(row, i, arm):
    assert row["round"] == i and row["arm"] == arm and row["graph_replays"] == 127
    assert row["forced"] == 128
    n = participant(arm)
    assert row["token_query"] == 3 * (48 - n) and row["fragment"] == 48 - n
    hit = row["pv"]
    assert hit["variant"] == 1017 and hit["calls"] == 4 * n
    assert hit["by_keys"] == dict.fromkeys(map(str, KEYS), n)
    assert hit["fit_layers"] == n and hit["fit_calls"] == 4 * n
    assert hit["checked_heads"] == 16 * n and hit["rescue_waves"] >= 0
    assert all(math.isfinite(row[x]) and row[x] > 0 for x in TIMES)
    assert row["wall_s"] >= max(row["prefill_s"], row["decode_s"])


def analyze(d):
    assert __debug__ and d["complete"] and d["rounds"] >= 6 and d["rounds"] % 6 == 0
    assert d["graph"] == "FULL_DECODE_ONLY" and d["forced_trajectory"] == TRAJECTORY
    assert d["sizes"] == [32768, 8192, 128] and d["variant"] == 1017
    assert len(d["samples"]) == 3 * d["rounds"]
    for arm, layers in PROTECTED.items():
        scope = {str(h): 256 for h in range(48) if h not in layers}
        assert d["coverage"][arm] == {str(k): scope for k in KEYS}
    m = {arm: [] for arm in PROTECTED}
    for j, row in enumerate(d["samples"]):
        i, slot = divmod(j, 3)
        arm = ORDER[i % 6][slot]
        check_sample(row, i, arm)
        m[arm].append(row)
    out = {}
    for arm, rows in m.items():
        out[arm] = {}
        for k in TIMES:
            vals = [x[k] * 1000 for x in rows]
            diff = [v - a[k] * 1000 for v, a in zip(vals, m["full"], strict=True)]
            out[arm][k] = dict(
                median_ms=statistics.median(vals),
                added_ms=statistics.median(diff),
                ci95_ms=ci(diff),
                slower=sum(v > 0 for v in diff),
            )
    return out


def measure(engine, report, proof, args):
    from bw1000_official_aiter_graph import publish, sample_request
    from pv_common import inputs, rpc, sampler

    assert args.schedule_pair is None and not any([args.natural, args.profile, args.solo, args.first_pair])
    assert args.rounds >= 6 and args.rounds % 6 == 0
    assert args.variant == 1017 and sorted(args.keys) == KEYS and args.tail == 256
    assert {
        (t["keys"], t["dtype"])
        for t in proof["tests"]
        if t["accuracy"]["1017"]["same_l2"] < 0.01 and t["layer"] == 47
    } == {(n, dt) for n in KEYS for dt in ("bf16", "fp16")}
    prompt, _ = inputs()
    params = sampler()
    path = Path("layer-pair.json")
    r = dict(
        variant=1017,
        rounds=args.rounds,
        sizes=[len(prompt), report["chunk"], 128],
        binary=report["binary"],
        stage=report["stage"],
        proof=hashlib.sha256(Path("/work/proof.json").read_bytes()).hexdigest(),
        graph=report["graph_mode"],
        board=report["dispatch"]["pci_bus_id"],
        coverage={},
        samples=[],
        complete=False,
    )
    for i in range(-2, args.rounds):
        for arm in ORDER[i % 6]:
            info = rpc(engine, "test_protected_layers", list(PROTECTED[arm]))
            assert info["binary"] == r["binary"] and info["stage"] == r["stage"] and info["variant"] == 1017
            assert r["coverage"].setdefault(arm, info["coverage"]) == info["coverage"]
            item = sample_request(engine, prompt, params, i)
            assert item["output_token_sha256"] == TRAJECTORY
            a = item["audit"]
            assert a["attention_kv_lengths"] == dict.fromkeys(KEYS, 48)
            assert [k for k in a["scheduled_items"] if k > 1] == [8192] * 4
            f = a["feature_dispatch"]
            row = dict(
                round=i,
                arm=arm,
                graph_replays=a["graph_replays"],
                forced=a["frozen_output_steps"],
                pv=a["pv"],
                token_query=f.get("wave_token_query", 0),
                fragment=f.get("wave_fragment_schedule", 0),
                **{k: item[k] for k in TIMES},
            )
            check_sample(json.loads(json.dumps(row)), i, arm)
            if i >= 0:
                r["samples"].append(row)
                publish(path, r)
    r.update(complete=True, forced_trajectory=TRAJECTORY)
    r["summary"] = analyze(json.loads(json.dumps(r)))
    publish(path, r)
    print(r["summary"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("pairs", type=Path)
    a.add_argument("op", type=Path)
    args = a.parse_args()
    d = json.loads(args.pairs.read_bytes())
    proof = json.loads(args.op.read_bytes())
    assert proof["verified"] and hashlib.sha256(args.op.read_bytes()).hexdigest() == d["proof"]
    assert all(d[k] == proof[k] for k in ("binary", "stage"))
    assert analyze(d) == d["summary"]
    print(json.dumps(d["summary"], indent=2, allow_nan=False))
