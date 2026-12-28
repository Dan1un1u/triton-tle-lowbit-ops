"""Counterfactual routing on every original request, never for latency."""
import math
from pathlib import Path
import re

COUNTS = ("rank_order","membership","selected_logit_changes","weight_changes")


def validate(data):
    assert data["diagnostic"] and data["complete"]
    assert data["shards"] == list(range(6))
    rows=data["rows"]
    assert len(rows)==len({r["request"] for r in rows})==384
    assert re.fullmatch("[0-9a-f]{64}",data["binary"])
    for i,r in enumerate(rows):
        assert (r["shard"],r["index"])==divmod(i,64)
        assert all(re.fullmatch("[a-f0-9]{64}",r[k]) for k in ("request","response"))
        assert r["replays"]==127 and r["calls"]==192 and r["forced"]==0
        assert r["rows"]==48*127 and r["elements"]==128*r["rows"]
        assert r["changed_outputs"]==[0]*4
        assert 0<=r["logits_l2"]<.01 and 0<=r["max_row_l2"]<.01
        assert 0<=r["equal_reference_boundary"]<=r["rows"]
        assert 0<=r["logits_changed"]<=r["elements"]
        assert 0<=r["any_change"]<=min(r["rows"],r["logits_changed"])
        assert math.isfinite(r["weight_l2"]) and r["weight_l2"]>=0
        events=r["events"]
        assert [a[0] for a in events]==sorted({a[0] for a in events})
        for pos,order,member,logits,weight in events:
            assert 0<=pos<r["rows"] and member<=order and weight<=logits
            flags=[order,member,logits,weight]
            assert set(flags)<={0,1} and any(flags)
        assert len(events)<=r["any_change"]
        assert [r[k] for k in COUNTS]==[sum(x[i] for x in events) for i in range(1,5)]


def run(engine,report,args):
    from pv_common import read_inputs,natural_request,rpc,sampler
    from system_study import hit_proof
    from bw1000_official_aiter_graph import publish
    assert not Path("/unseen/panel.json").exists() and args.natural and args.shards==list(range(6))
    assert not args.limit and not args.extra_recall
    cases,_=read_inputs(args.shards,None)
    assert len(cases)==384
    target=Path("router-watch.json")
    data=dict(complete=False,diagnostic=True,shards=args.shards,
              binary=report["binary"],refinement=report["refinement"],
              dataflow=report["dataflow"],board=report["dispatch"]["pci_bus_id"],
              graph_mode=report["graph_mode"],rows=[])
    params=sampler(True)
    for pos,(shard,index,item) in enumerate(cases):
        row,_=natural_request(engine,params,item[1])
        audit=row["audit"]
        hit_proof(audit, args.dataflow, report["expert_proof"])
        assert audit["pv"]["refinement"]==report["refinement"]
        assert audit["decode_mv"]==report["capture"]["projection_capture"]
        u=rpc(engine,"inspect_routing_events")
        assert u["checked"] and u["layers"]==list(range(48))
        assert u["replays"]==audit["graph_replays"]
        assert data.setdefault("compiled",u["binary"])==u["binary"]
        assert u["changed_outputs"]==[0]*4
        data["rows"].append(dict(shard=shard,index=index,request=row["input_hash"],response=row["output_hash"],
             calls=audit["pv"]["calls"],forced=audit["frozen_output_steps"],
             **{k:u[k] for k in (*COUNTS,"rows","replays","elements","changed_outputs",
                   "logits_l2","max_row_l2","logits_changed","any_change","weight_l2",
                   "equal_reference_boundary","events")}))
        print("router-watch",pos,u["rank_order"],u["membership"],u["selected_logit_changes"],flush=True)
        if pos%16==15:
            publish(target,data)
    data["complete"]=True
    validate(data)
    publish(target,data)


def compare(watch,base,new):
    """Match by exact input and response hashes. Never treat timing from the observer as a result."""
    validate(watch)
    assert watch["compiled"]==new["config"]["norm_router"]["binary"]
    assert len(base["rows"])==len(new["rows"])==384
    totals={k:0 for k in ["logits_changed","any_change","equal_reference_boundary",*COUNTS]}
    result={"base_repeat":0,"exact_outputs":0,"any_selected":0,"selected_and_changed":0,
            "any_membership":0,"set_and_changed":0,"rows":totals}
    for row,a,b in zip(watch["rows"],base["rows"],new["rows"],strict=True):
        assert row["request"]==a["request"]==b["request"]
        result["base_repeat"]+=row["response"]==a["response"]
        equal=a["response"]==b["response"]
        result["exact_outputs"]+=equal
        selected=bool(row["events"])
        result["any_selected"]+=selected
        result["selected_and_changed"]+=selected and not equal
        result["any_membership"]+=row["membership"]>0
        result["set_and_changed"]+=row["membership"]>0 and not equal
        for k in totals:
            totals[k]+=row[k]
    for k in ("logits_l2","weight_l2","max_row_l2"):
        result["worst_"+k]=max(row[k] for row in watch["rows"])
    return result
