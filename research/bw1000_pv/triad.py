"""Interleave frozen and two verified P127 variants on the same natural inputs.

All permutations are equally represented within each task. The assignment
uses only the task and anonymous index. No fixed tokens or numerical probes.
"""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ("frozen", "1017", "1099")
ORDERS = tuple(itertools.permutations(ARMS))
KEYS = (8192, 16384, 24576, 32768)
TIMES = ("prefill_s", "decode_s", "wall_s")
DOMAINS = {"hotpot": 192, "squad": 96, "lookup": 96}
ROOT = Path(__file__).resolve().parent / "evidence"


def strategies(v):
    if v == 1099:
        return ARMS
    if v == 1125:
        return ("frozen", "1119", "1125")
    assert v in range(1117, 1125)
    return ("frozen", "1099", str(v))


def assigned(entries, panel=ARMS):
    permutations = tuple(itertools.permutations(panel))
    pool = defaultdict(list)
    for shard, index, domain in entries:
        assert domain in DOMAINS and shard in range(6) and index in range(64)
        token = f"BW1000-P127-20261226|{shard}|{index}".encode()
        pool[domain].append((shard, hashlib.sha256(token).hexdigest(), index))
    assert {k: len(v) for k, v in pool.items()} == DOMAINS
    orders = {}
    for entries in pool.values():
        for rank, (shard, _, index) in enumerate(sorted(entries)):
            orders[shard, index] = permutations[rank % 6]
    assert len(orders) == 384
    return orders


def measure():
    from bw1000_official_aiter_graph import publish
    from pv_common import (
        BASE,
        CASE_HASH,
        inputs,
        install,
        natural_request,
        read_inputs,
        rpc,
        sampler,
    )
    from vllm import LLM

    launch = json.loads(Path("run.json").read_bytes())
    test = launch["tested"]
    trial = launch.get("triad_variant", 1099)
    panel = strategies(trial)
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="pv_worker.Audit",
    )
    engine = LLM(**options)
    audit = install(engine, True, True)
    board = audit["dispatch"]["pci_bus_id"]
    assert board == int(test["pci"][5:7], 16)
    cases, _ = read_inputs(list(range(6)), 0)
    orders = assigned([(s, i, c[0]) for s, i, c in cases], panel)
    params = sampler(True)
    proof = test["proof"]
    assert proof["sha256"] == hashlib.sha256(Path("/work/proof.json").read_bytes()).hexdigest()
    payload = dict(
        trial=trial,
        board=board,
        source=launch["pinned"],
        probe=launch["probe"],
        cases=CASE_HASH,
        binary=proof["binary"],
        stage=proof["stage"],
        op=proof["sha256"],
        image=test["image"],
        graph=audit["graph_mode"],
        lengths=[audit[k] for k in ("input_tokens", "output_tokens", "chunk", "pages")],
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
        capture=[
            audit["capture"][k] for k in ("matrix_key_decode", "matrix_value_decode", "packed_k_decode")
        ],
        policies={},
        complete=False,
        warmup=[],
        rows=[],
    )
    path = Path("triad.json")
    for j in range(-2, len(cases)):
        if j < 0:
            s, i, x = -1, -1, ("warmup", inputs()[0])
            order = panel if j == -2 else panel[::-1]
        else:
            s, i, x = cases[j]
            order = orders[s, i]
        group = dict(shard=s, index=i, domain=x[0], order=order, values={})
        for arm in order:
            # Construct a verified observer, including for the off arm.
            # The original methods are restored *before* entering timing.
            v = (1125 if trial == 1125 else 1099) if arm == "frozen" else int(arm)
            plan = rpc(engine, "arm_pv", v, list(KEYS), 256)
            assert (
                plan["variant"] == v
                and plan["binary"] == proof["binary"]
                and plan["stage"] == proof["stage"]
            )
            assert all(plan["coverage"][str(n)] == {str(h): 256 for h in range(48)} for n in KEYS)
            assert payload["policies"].setdefault(str(v), plan["policy"]) == plan["policy"]
            enabled = arm != "frozen"
            assert rpc(engine, "select_pv", enabled) == enabled
            result, _ = natural_request(engine, params, x[1])
            assert rpc(engine, "select_pv", False) is False
            assert group.setdefault("input_hash", result["input_hash"]) == result["input_hash"]
            a = result["audit"]
            assert a["attention_kv_lengths"] == dict.fromkeys(KEYS, 48)
            hits = [a["feature_dispatch"].get(k, 0) for k in ("wave_token_query", "wave_fragment_schedule")]
            guards = None
            p = a["pv"]
            if enabled:
                assert hits == [0, 0] and p["variant"] == v and p["fit_calls"] == p["calls"] == 192
                assert p["by_keys"] == dict.fromkeys(KEYS, 48) and p["checked_heads"] == 768
                guards = [
                    *(p["shifted_heads"].get(k, 0) for k in KEYS),
                    p["shifted_tiles"],
                    p["rescue_waves"],
                ]
                hits.append(p["calls"])
            else:
                assert p is None and hits == [144, 48]
                hits.append(0)
            group["values"][arm] = dict(
                **{k: result[k] for k in TIMES},
                output_hash=result["output_hash"],
                coverage=hits,
                graphs=a["graph_replays"],
                forced=a["frozen_output_steps"],
                guards=guards,
            )
        payload["warmup" if j < 0 else "rows"].append(group)
        print("group", j, order, *[round(group["values"][k]["wall_s"], 6) for k in panel], flush=True)
        if j < 3 or j % 8 == 7:
            publish(path, payload)
    payload.update(complete=True)
    validate(payload)
    publish(path, payload)


def validate(payload):
    panel = strategies(payload.get("trial", 1099))
    assert (
        payload["complete"] and payload["sampling"] == [0, 0, 128, True] and payload["capture"] == [48] * 3
    )
    assert payload["graph"] == "FULL_DECODE_ONLY" and payload["lengths"] == [32768, 128, 8192, 520]
    assert payload["policies"] == {v: f"P127-{v}-8192-16384-24576-32768-tail256" for v in panel[1:]}
    assert len(payload["rows"]) == 384 and len(payload["warmup"]) == 2
    orders = assigned([(x["shard"], x["index"], x["domain"]) for x in payload["rows"]], panel)
    assert len({x["input_hash"] for x in payload["rows"]}) == 384
    for j, group in enumerate(payload["warmup"] + payload["rows"]):
        if j < 2:
            expected = panel if j == 0 else panel[::-1]
            assert group["domain"] == "warmup"
        else:
            expected = orders[group["shard"], group["index"]]
        assert tuple(group["order"]) == expected and set(group["values"]) == set(panel)
        for arm, z in group["values"].items():
            assert z["graphs"] == 127 and not z["forced"] and len(z["output_hash"]) == 64
            assert all(math.isfinite(z[k]) and z[k] > 0 for k in TIMES)
            assert z["wall_s"] >= z["prefill_s"] + z["decode_s"]
            if arm == "frozen":
                assert z["coverage"] == [144, 48, 0] and z["guards"] is None
            else:
                assert z["coverage"] == [0, 0, 192] and len(z["guards"]) == 6
                assert all(type(t) is int and t >= 0 for t in z["guards"])


def analyze(payload, op_record=None):
    import numpy as np

    validate(payload)
    trial = payload.get("trial", 1099)
    panel = strategies(trial)
    stem = "b80h" if trial == 1099 else "b82h"
    proof = "b80s-op" if trial == 1099 else "b82-screen"
    if trial == 1125:
        stem, proof = "b83", "b83-both"
    pin = json.loads((ROOT / f"{stem}-release.json").read_bytes())
    assert pin["variant"] == trial
    source = op_record or ROOT / f"{proof}.json"
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == payload["op"]
    recipe = json.loads(raw)
    assert recipe["verified"] and recipe["args"]["verify"]
    assert {int(v) for v in panel[1:]}.issubset(recipe["args"]["variants"])
    assert recipe["binary"] == pin["binary"] and recipe["stage"] == payload["stage"]
    assert payload["binary"] == pin["binary"] and payload["source"] == pin["source"]
    assert payload["image"] == json.loads((ROOT / "b74g-receipt.json").read_bytes())["image"]
    assert payload["stage"] == json.loads((ROOT / f"{proof}.json").read_bytes())["stage"]
    rows = payload["rows"]
    gated = {}
    for v in panel[1:]:
        base = json.loads((ROOT / f"natural-{v}-pairs.json").read_bytes())
        by_key = {(x["meta"]["shard"], x["meta"]["index"]): x for x in base["rows"]}
        assert len(by_key) == 384
        arms = (v, "frozen") if v == panel[1] else (v,)
        for arm in arms:
            matching = 0
            for g in rows:
                x = by_key[g["shard"], g["index"]]
                assert all(x["meta"][k] == g[k] for k in ("domain", "input_hash"))
                assert x["meta"]["cases"] == payload["cases"]
                matching += int(
                    x["values"]["frozen" if arm == "frozen" else "pv"]["output_hash"]
                    == g["values"][arm]["output_hash"]
                )
            gated[arm] = matching

    def times(arm, metric):
        return np.array([r["values"][arm][metric] for r in rows]) * 1000

    # Paired resampling by task and shard. These intervals describe input
    # variation within one engine; not host-to-host reproducibility.
    rng = np.random.default_rng(261226)
    bins = []
    for d, n in DOMAINS.items():
        for s in range(6):
            pos = [i for i, x in enumerate(rows) if x["domain"] == d and x["shard"] == s]
            assert len(pos) == n // 6
            bins.append(rng.choice(pos, (20000, len(pos))).astype(np.int16))
    indices = np.hstack(bins)
    report = dict(
        prompts=len(rows),
        requests=len(rows) * 3,
        matches=gated,
        orders=dict(Counter("-".join(g["order"]) for g in rows)),
        guard_matches=sum(g["values"][panel[1]]["guards"] == g["values"][panel[2]]["guards"] for g in rows),
        token_matches=sum(
            g["values"][panel[1]]["output_hash"] == g["values"][panel[2]]["output_hash"] for g in rows
        ),
        means_ms={a: {k: float(times(a, k).mean()) for k in TIMES} for a in panel},
        pairs={},
    )
    for a, b in itertools.combinations(panel, 2):
        first = np.array([r["order"].index(a) < r["order"].index(b) for r in rows])
        assert first.sum() == 192
        result = report["pairs"][b + "_vs_" + a] = {}
        for key in TIMES:
            delta = times(a, key) - times(b, key)
            mean = delta[indices].mean(1)
            result[key] = dict(
                mean_ms=float(delta.mean()),
                median_ms=float(np.median(delta)),
                ab_ms=float(delta[first].mean()),
                ba_ms=float(delta[~first].mean()),
                wins=int((delta > 0).sum()),
                ci95_ms=np.percentile(mean, [2.5, 97.5]).tolist(),
            )
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inspect", type=Path)
    p.add_argument("--summary", type=Path)
    p.add_argument("--op-record", type=Path, help="Use the measured two-variant op.json for a fresh rerun")
    a = p.parse_args()
    if a.inspect:
        summary = analyze(json.loads(a.inspect.read_bytes()), a.op_record)
        if a.summary:
            with a.summary.open("x", encoding="utf8") as f:
                json.dump(summary, f, allow_nan=False, indent=2)
                f.write("\n")
        print(json.dumps(summary, indent=2))
    else:
        measure()
