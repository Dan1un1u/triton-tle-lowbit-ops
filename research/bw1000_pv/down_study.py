"""Measure a Prefill projection or a cross-layer merge without recapturing Decode."""
import hashlib
import json
import math
from pathlib import Path
import statistics

from prefill_rules import validated
from schedule_audit import TIMES, TRAJECTORY, ci
from system_study import sequence, hit_proof, KEYS


def validate(data, moe, operation, joint):
    data = json.loads(json.dumps(data))
    assert data["complete"] and data["rounds"] >= 16 and data["rounds"] % 4 == 0
    assert data["graph_mode"] == "FULL_DECODE_ONLY" and data["shape"] == [32768,8192,128]
    assert len(data["samples"]) == 2 * data["rounds"]
    across = "mix_proof" in data
    if across:
        shadow = data["mix_proof"]
        assert shadow["mode"] == "shadow" and shadow["verified"] and shadow["changes"] == [0,0,0]
        assert shadow["calls"] == 188 and shadow["final"] == 4 and shadow["code"]["sha256"]
        assert data["flows"][0] in ("1153/256/pack4_kn", "1153/256/pack4_kn/cd_base")
        assert data["flows"] == [data["flows"][0]]*2
    else:
        assert data["flows"] == ["1153/256/pack4_kn", "1153/256/pack4_kn/cd_base"]
    assert operation["verified"] and operation["binary"] == data["binary"]
    validated(data["policy"], operation)
    assert joint["query_exact"] and joint["page_bytes_exact"] and joint["calls"] == 192
    assert moe["complete"] and len(moe["tests"]) == 4 and moe["source"]["graph_replays"] == 127
    expert = data["expert"]
    for t in moe["tests"]:
        assert expert["mix256"] == t["mix256"]
        for k in data["flows"][1].split("/")[2:]:
            assert t["kernels"][k] == expert["kernels"][k]
            for variant in (k,k+"_mix"):
                check = t["with_mix"]["check"][variant]
                assert moe["correct"][variant] and check["down_exact"] and check["out_exact"]
                assert check["codes_and_scales_exact"]
                assert max(check[s] for s in ("out_l2","down_l2","recovered_l2")) < .01
    seen = [[],[]]
    for ix, y in enumerate(data["samples"]):
        r, j = divmod(ix,2)
        i = sequence([0,1],r)[j]
        assert y["round"] == r and y["arm"] == i and y["hash"] == TRAJECTORY
        assert all(math.isfinite(y[t]) and 0 < y[t] <= y["wall_s"] for t in TIMES)
        a = y["audit"]
        assert a["frozen_output_steps"] == 128 and a["graph_replays"] == 127
        assert [n for n in a["scheduled_items"] if n] == [8192]*4+[1]*127
        for key in ("decode_pages","decode_mv","decode_route"):
            assert a[key] == data[key] and not a[key].get("shadow",False)
        q = a["producer"]
        assert q["calls"] == 192 and q["captured"] == 48 and not q["checked"]
        assert q["binary"] == joint["producer"] and q == data["samples"][0]["audit"]["producer"]
        assert ("mix_norm" in a) == across
        if across:
            m = a["mix_norm"]
            assert m["code"] == shadow["code"] and m["mode"] == ("rowparity" if i else "split")
        hit_proof(a, data["flows"][i], expert)
        pv = a["pv"]
        assert pv["variant"] == 1153 and pv["refinement"] == data["policy"]
        assert pv["calls"] == 192 and pv["by_keys"] == a["attention_kv_lengths"] == dict.fromkeys(map(str,KEYS),48)
        assert pv["effective"] == data["policy"]["counts"]
        seen[i].append(y)
    summary = {}
    for key in TIMES:
        delta = [(a[key]-b[key])*1000 for a,b in zip(*seen, strict=True)]
        summary[key] = dict(median_ms=[statistics.median(y[key] for y in v)*1000 for v in seen],
                            saved_ms=statistics.median(delta), ci95_ms=ci(delta),
                            wins=sum(x>0 for x in delta))
    return summary


def run(engine, report, args):
    from pv_common import inputs, sampler
    from system_study import select
    from bw1000_official_aiter_graph import publish, sample_request

    flows = [args.dataflow if args.mix_cross else args.dataflow.rsplit("/",1)[0], args.dataflow]
    label = "mix" if args.mix_cross else "down"
    prompt, _ = inputs()
    params = sampler()
    target = Path(label+"-cross.json")
    moe = Path("moe-proof.json").read_bytes()
    assert hashlib.sha256(moe).hexdigest() == report["expert_proof"]["sha256"]
    data = dict(flows=flows, rounds=args.rounds, samples=[], complete=False,
                binary=report["binary"], policy=report["refinement"],
                expert=report["expert_proof"], graph_mode=report["graph_mode"],
                shape=[len(prompt),report["chunk"],128], board=report["dispatch"]["pci_bus_id"],
                decode_mv=report["capture"]["projection_capture"])
    if args.mix_cross:
        from pv_common import rpc
        assert rpc(engine, "select_mix_norm", "shadow") == "shadow"
        shadow = sample_request(engine, prompt, params, -5)["audit"]
        data["mix_proof"] = shadow["mix_norm"]
        publish(target, data)
        print("mix shadow", data["mix_proof"], flush=True)
        hit_proof(shadow, args.dataflow, data["expert"])
        assert shadow["graph_replays"] == 127
    for r in range(-2, args.rounds):
        for i in sequence([0,1],r):
            if args.mix_cross:
                mode = ("split","rowparity")[i]
                assert rpc(engine, "select_mix_norm", mode) == mode
            else:
                select(engine, flows[i], data["expert"])
            y = sample_request(engine,prompt,params,r)
            a = y["audit"]
            hit_proof(a, flows[i], data["expert"])
            for key in ("decode_mv","decode_pages","decode_route"):
                assert data.setdefault(key,a[key]) == a[key]
            if r>=0:
                data["samples"].append(dict(round=r, arm=i, hash=y["output_token_sha256"],
                                            audit=a, **{k:y[k] for k in TIMES}))
            print(label,r,i,round(y["prefill_s"],6),round(y["wall_s"],6),flush=True)
        publish(target,data)
    data["complete"] = True
    data["summary"] = validate(data,json.loads(moe),json.loads(Path("proof.json").read_bytes()),
                               json.loads(Path("joint.json").read_bytes()))
    publish(target,data)
