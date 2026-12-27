"""One-engine fixed-trajectory counterfactuals. No deployment claim from these timings."""

import json
import math
import statistics
from pathlib import Path

import prefill_rules as rules
from schedule_audit import TIMES, TRAJECTORY, ci
from system_study import sequence, hit_proof, KEYS


def decode(s, proof):
    if s in ("1119","1153","1175","1176","1232","1233"):
        v = int(s)
        assert v in proof["args"]["variants"] and proof["verified"] and proof["args"]["tail"]==256
        ok={(t["keys"],t["dtype"]) for t in proof["tests"]
            if t["tail"]==256 and t["accuracy"][s]["full_matches_ready"]
            and 0<=t["accuracy"][s]["same_l2"]<.01}
        assert ok=={(n,d) for n in KEYS for d in ("fp16","bf16")}
        return v,None
    rec, _ = rules.plan(s.split("+"))
    rules.validated(rec,proof)
    return rec["default"],rec


def analyze(data, proof):
    assert __debug__ and data["trajectory"]==TRAJECTORY and data["complete"]
    assert data["shape"]==[32768,8192,128] and data["graph_mode"]=="FULL_DECODE_ONLY"
    assert data["binary"]==proof["binary"] and data["stage"]==proof["stage"]
    assert data["arms"][0]=="1119" and data["arms"][1]=="1153"
    arms=data["arms"]
    specs=[decode(s,proof) for s in arms]
    assert len(set(arms))==len(arms) and len(arms)>2
    rounds=data["rounds"]
    assert rounds>=8 and rounds%(len(arms)*2)==0
    assert len(data["samples"])==rounds*len(arms)
    seen=[[] for _ in arms]
    for i,item in enumerate(data["samples"]):
        r,j=divmod(i,len(arms))
        index=item["arm"]
        assert item["round"]==r and index==sequence(list(range(len(arms))),r)[j]
        assert item["replays"]==127 and item["producer"]==192 and item["mix"]==192
        assert item["experts"]=={"square":192}
        assert all(math.isfinite(item[k]) and 0<item[k]<=item["wall_s"] for k in TIMES)
        v,rec=specs[index]
        p=item["pv"]
        assert p["variant"]==v and p.get("refinement")==rec and p["calls"]==192
        assert p["fit_layers"]==48 and p["by_keys"]==dict.fromkeys(map(str,KEYS),48)
        if rec:
            assert p["effective"]==rec["counts"]
        assert 0<=p["rescue_waves"]<=192*p["waves_per_launch"]
        seen[index].append(item)
    pairs={}
    for i in range(len(arms)):
        for j in range(i+1,len(arms)):
            stats={}
            for k in TIMES:
                v=[(a[k]-b[k])*1e3 for a,b in zip(seen[i],seen[j],strict=True)]
                stats[k]=dict(saved_ms=statistics.median(v),ci95_ms=ci(v),wins=sum(x>0 for x in v))
            pairs[f"{i}-{j}"]=stats
    return dict(median_ms=[{k:statistics.median(s[k]*1e3 for s in a) for k in TIMES} for a in seen],
                pairs=pairs,rescues=[max(s["pv"]["rescue_waves"] for s in a) for a in seen])


def run(engine, report, proof, args):
    from pv_common import inputs, rpc, sampler
    from bw1000_official_aiter_graph import publish, sample_request

    assert args.solo and not args.natural and not args.timeline
    assert args.variant==1153 and not any((args.refine_v,args.prefill_map,args.snapshot_layers))
    assert args.dataflow=="1153/256/square" and args.producer=="both" and args.decode_route=="key"
    assert not any((args.decode_pages,args.mv_gate,args.mv_o))
    arms=args.site_arms
    assert arms[:2]==["1119","1153"] and len(set(arms))==len(arms)
    assert args.rounds>=8 and args.rounds%(2*len(arms))==0
    specs=[decode(s,proof) for s in arms]
    prompt,_=inputs()
    params=sampler()
    path=Path("sites.json")
    data=dict(arms=arms,rounds=args.rounds,board=report["dispatch"]["pci_bus_id"],
              shape=[len(prompt),report["chunk"],128],graph_mode=report["graph_mode"],
              binary=report["binary"],stage=report["stage"],producer=report["producer_check"]["sha256"],
              route=report["route"]["binary"],complete=False,samples=[])
    assert not rpc(engine,"select_pv",False)
    for r in range(-2,args.rounds):
        for i in sequence(list(range(len(arms))),r):
            v,rec=specs[i]
            identity=rpc(engine,"arm_pv",v,list(KEYS),256)
            assert identity["binary"]==data["binary"] and identity["stage"]==data["stage"]
            assert identity["coverage"]==report["coverage"] and identity["variant"]==v
            if rec:
                assert rpc(engine,"configure_sites",rec)==rules.plan(rec["specs"])[1]
            assert rpc(engine,"select_pv",True)
            y=sample_request(engine,prompt,params,r)
            assert y["output_token_sha256"]==TRAJECTORY
            hit=y["audit"]
            assert hit["frozen_output_steps"]==128 and hit["graph_replays"]==127
            assert [s for s in hit["scheduled_items"] if s]==[8192]*4+[1]*127
            assert hit["attention_kv_lengths"]==hit["pv"]["by_keys"]
            assert hit["pv"]["calls"]==192 and hit["pv"]["variant"]==v
            assert hit["pv"].get("refinement")==rec
            assert hit["producer"]["captured"]==48 and not hit["producer"]["checked"]
            assert hit["decode_route"]["captured"]==48 and hit["decode_route"]["mode"]=="key"
            assert hit["decode_route"]["binary"]==data["route"]
            expert=hit_proof(hit,args.dataflow,report["expert_proof"])
            assert not rpc(engine,"select_pv",False)
            if r>=0:
                data["samples"].append(dict(round=r,arm=i,pv=hit["pv"],replays=127,
                  producer=hit["producer"]["calls"],**expert,**{k:y[k] for k in TIMES}))
                if (len(data["samples"])%len(arms))==0:
                    publish(path,data)
                print("site",r,i,round(y["prefill_s"],6),round(y["wall_s"],6),hit["pv"]["rescue_waves"],flush=True)
    data.update(complete=True,trajectory=TRAJECTORY)
    data["summary"]=analyze(json.loads(json.dumps(data)),proof)
    publish(path,data)
    print("fixed profile crossover",data["summary"]["median_ms"],flush=True)
