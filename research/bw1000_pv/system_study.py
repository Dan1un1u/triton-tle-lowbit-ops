"""Paired crossover of attention and expert changes within one existing Decode graph."""

import hashlib
import json
import math
import statistics
from pathlib import Path

from schedule_audit import TIMES, TRAJECTORY, ci

KEYS = (8192, 16384, 24576, 32768)


def sequence(arms, row):
    # Latin square followed by its reversal. Each arm sees every position.
    n = len(arms)
    r = row % n
    order = arms[r:] + arms[:r]
    return order if (row // n) % 2 == 0 else order[::-1]


def parse(arm):
    v, mix, *kernels = arm.split("/")
    assert int(mix) in (0, 256) and len(kernels) == len(set(kernels))
    return int(v), int(mix), kernels


def analyze(data):
    assert __debug__ and data["complete"] and data["graph_mode"] == "FULL_DECODE_ONLY"
    assert data["trajectory"] == TRAJECTORY and data["shape"] == [32768, 8192, 128]
    arms = data["arms"]
    assert arms[0] == "1119/0" and len(arms) == len(set(arms)) and len(arms) >= 2
    n = data["rounds"]
    assert n >= 8 and n % (2 * len(arms)) == 0 and len(data["samples"]) == len(arms) * n
    positions = {a: [] for a in arms}
    for i, s in enumerate(data["samples"]):
        r, j = divmod(i, len(arms))
        arm = sequence(arms, r)[j]
        assert s["arm"] == arm and s["round"] == r and s["replays"] == 127
        attn, mix, names = parse(arm)
        assert s.get("experts", {}) == dict.fromkeys(names, 192)
        p = s["pv"]
        assert p["calls"] == 192 and p["variant"] == attn and p["fit_layers"] == 48
        assert p["by_keys"] == dict.fromkeys(map(str, KEYS), 48)
        assert s["mix"] == (192 if mix else 0)
        assert all(math.isfinite(s[k]) and 0 < s[k] <= s["wall_s"] for k in TIMES)
        positions[arm].append(s)
    pairs = {}
    for j, a in enumerate(arms[:-1]):
        for b in arms[j+1:]:
            stats = {}
            for k in TIMES:
                t = [1e3 * (x[k] - y[k]) for x, y in zip(positions[a], positions[b], strict=True)]
                stats[k] = dict(saved_ms=statistics.median(t), ci95_ms=ci(t), wins=sum(x > 0 for x in t))
            pairs[a + " -> " + b] = stats
    return dict(median_ms={arm: {k: statistics.median(t[k] * 1e3 for t in rows) for k in TIMES}
                           for arm, rows in positions.items()}, pairs=pairs)


def provision():
    path = Path("moe-proof.json")
    proof = json.loads(path.read_bytes())
    assert proof["complete"] and proof["correct"]["mix256"]
    assert len(proof["tests"]) == 4
    code = proof["tests"][0]["mix256"]
    for t in proof["tests"]:
        assert t["mix256"] == code
        v = t["with_mix"]["check"]["mix256"]
        assert all(v[k] for k in ("codes_and_scales_exact", "down_exact", "out_exact"))
        assert max(v[k] for k in ("down_l2", "out_l2", "recovered_l2")) < .01
    verified = {}
    for name, binary in proof["tests"][0].get("kernels", {}).items():
        if proof["correct"].get(name) and all(t["kernels"][name] == binary and all(
                t["with_mix"]["check"][name][k] for k in
                ("codes_and_scales_exact", "down_exact", "out_exact")) for t in proof["tests"]):
            verified[name] = binary
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "mix256": code, "kernels": verified}


def select(engine, arm, proof):
    from pv_common import rpc
    _, cols, kernels = parse(arm)
    assert rpc(engine, "select_mixer", cols) == cols
    assert all(k in proof["kernels"] for k in kernels)
    assert rpc(engine, "select_experts", kernels) == kernels


def mix_stamp(run, audit):
    """Bind the measured layer bridge to its own untimed residual/INT8/scale comparison."""
    control = run.get("mix_reference")
    active = audit.get("mix_norm")
    if control is None:
        assert active is None
        return
    assert control["verified"] and control["mode"]=="shadow" and control["changes"]==[0,0,0]
    assert control["calls"]==188 and control["final"]==4
    assert active == dict(mode="rowparity", calls=188, final=4, code=control["code"], verified=True)
    assert audit["mixer"]["calls"]==4 and audit["mixer"]["cols"]==256


def hit_proof(hit, arm, proof):
    _, cols, names = parse(arm)
    m = hit["mixer"]
    assert m["cols"] == cols and m["code"] == (proof["mix256"] if cols else None)
    cross = hit.get("mix_norm")
    fused = cross and cross["mode"] == "rowparity"
    if cross:
        assert cross["mode"] in ("split", "shadow", "rowparity")
        if cross["mode"] == "shadow":
            assert cross["changes"] == [0, 0, 0]
        assert cols and cross["verified"] and cross["code"]["sha256"]
        assert (cross["calls"], cross["final"]) == ((0,0) if cross["mode"] == "split" else (188,4))
    assert m["calls"] == (4 if fused else 192 if cols else 0)
    experts = hit["expert_next"]
    assert experts["code"] == {k: proof["kernels"][k] for k in names}
    assert experts["calls"] == dict.fromkeys(names, 192)
    from panel_contract import validate, verify_live
    projections=hit.get("decode_mv",{})
    panel=validate(projections.get("modes",{}).get("gate"),arm)
    if panel:
        verify_live(projections.get("storage"),experts["calls"],panel,names=names)
    return {"mix": m["calls"], "experts": experts["calls"]}


def run(engine, report, proof, args):
    from pv_common import inputs, rpc, sampler
    from bw1000_official_aiter_graph import publish, sample_request

    arms = args.system_arms
    rounds = args.rounds
    assert arms[0] == "1119/0" and rounds >= 8 and rounds % (2 * len(arms)) == 0
    assert tuple(args.keys) == KEYS and args.tail == 256 and not any((
        args.natural, args.solo, args.first_pair, args.schedule_pair, args.profile, args.layer_probe))
    moe = provision() if any(not x.endswith("/0") for x in arms) else None
    for arm in arms:
        v, cols, names = parse(arm)
        assert cols in (0, 256) and v in proof["args"]["variants"]
        assert {(t["keys"], t["dtype"]) for t in proof["tests"]
                if t["accuracy"][str(v)]["same_l2"] < .01 and t["layer"] == 47 and t["tail"] == 256
                } == {(n, dt) for n in KEYS for dt in ("fp16", "bf16")}
    prompt, _ = inputs()
    assert len(prompt) == 32768
    params = sampler()
    path = Path("system.json")
    data = dict(arms=arms, rounds=rounds, complete=False, shape=[len(prompt), report["chunk"], 128],
                board=report["dispatch"]["pci_bus_id"], graph_mode=report["graph_mode"],
                binary=report["binary"], stage=report["stage"], moe=moe, samples=[],
                proof=hashlib.sha256(Path("proof.json").read_bytes()).hexdigest())
    assert not rpc(engine, "select_pv", False)
    for r in range(-2, rounds):
        for arm in sequence(arms, r):
            v, cols, names = parse(arm)
            plan = rpc(engine, "arm_pv", v, list(KEYS), 256)
            assert plan["binary"] == data["binary"] and plan["stage"] == data["stage"]
            assert plan["coverage"] == report["coverage"] and plan["variant"] == v
            select(engine, arm, moe)
            assert rpc(engine, "select_pv", True)
            y = sample_request(engine, prompt, params, r)
            assert y["output_token_sha256"] == TRAJECTORY
            hit = y["audit"]
            assert hit["frozen_output_steps"] == 128 and hit["graph_replays"] == 127
            assert [s for s in hit["scheduled_items"] if s > 1] == [8192] * 4
            assert hit["attention_kv_lengths"] == hit["pv"]["by_keys"] == dict.fromkeys(KEYS, 48)
            assert not any(hit["feature_dispatch"].get(k, 0)
                           for k in ("wave_token_query", "wave_fragment_schedule"))
            expert = hit_proof(hit, arm, moe)
            assert not rpc(engine, "select_pv", False)
            if r >= 0:
                data["samples"].append(dict(round=r, arm=arm, pv=hit["pv"], replays=127,
                                            **expert, **{k: y[k] for k in TIMES}))
                publish(path, data)
    data.update(complete=True, trajectory=TRAJECTORY)
    data["summary"] = analyze(json.loads(json.dumps(data)))
    publish(path, data)
    print("balanced system crossover", data["summary"], flush=True)
