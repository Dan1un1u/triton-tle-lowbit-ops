"""Timing and binary-route audit. Inference timings come from clean processes only."""
import argparse
import collections
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
from statistics import median

import layer_plan
from score import check_cfg, pointer, read

METRICS=("prefill_s","decode_s","wall_s")


def timing(z):
    assert min(z[k] for k in METRICS)>0
    assert z["wall_s"]>=z["prefill_s"]+z["decode_s"]-1e-5
    return [z[k]*1000 for k in METRICS]


def proof(case, cfg, arm, trajectory):
    assert case["decode_graph_replays"]==127 and case["output_token_sha256"]==trajectory
    assert sorted(w["rank"] for w in case["pv_workers"])==[0,1]
    counts=[]
    if cfg.get("verified_host"):
        n=127 if arm=="guard" else 0
        assert case["host_proof"]==[[0,127,n],[1,127,n]]
    applies=dict(cfg)
    applies.setdefault("fusion_policy",dict(extra_fp=[],keep_orbit=[],series={}))
    for w in case["pv_workers"]:
        assert w["mode"]==arm
        if cfg.get("gate_math"):
            from gate_live import proof as gate
            assert w["arithmetic"]==gate(cfg["gate_math"])
        if cfg.get("value_writer"):
            assert w["v_calls"]==w["v_layers"]==(48 if arm=="guard" else 0)
            assert w["v_checked"]==48
        if cfg.get("reduction"):
            from route_patch import PINS
            plan=cfg["reduction"]
            assert not plan["audit"] and plan["binaries"]==PINS
            action=arm=="guard"
            assert w["reduction"]==dict(kind=plan["kind"] if action else None,
                                       binary=PINS[plan["kind"]] if action else None,
                                       layers=list(range(48)) if action else [],checks=[])
        hits=w["hits"]
        steps=[(i,c) for i in range(48) for c in layer_plan.LENGTHS]
        assert [(i,c) for i,c,_ in hits]==([] if arm=="frozen" else steps)
        counts.append(dict(collections.Counter(
            layer_plan.select(applies,arm,i,c) for i,c,_ in hits)))
        assert all(sha==layer_plan.proof(applies,arm,i,c) for i,c,sha in hits)
    assert counts[0]==counts[1]
    assert sorted(z["rank"] for z in case["attention_dispatch"])==[0,1]
    for z in case["attention_dispatch"]:
        assert z["expanded_layers"]==(48 if arm=="frozen" else 0)
        assert all(z["context_calls"][str(c)]==48 for c in layer_plan.LENGTHS)
    return counts[0]


def interval(rows,n=4000):
    rng=random.Random(372)
    samples=sorted(median(rng.choices(rows,k=len(rows))) for _ in range(n))
    return [samples[int(.025*n)],samples[int(.975*n)-1]]


def medians(values):
    return list(map(median,zip(*values)))


def compare(control,case):
    assert len(control) == len(case) > 0
    assert all(len(x) == 3 for x in control + case)
    diffs=[[a-b for a,b in zip(old,new)] for old,new in zip(control,case)]
    gain=medians(diffs)
    return dict(paired_saved_ms=gain, paired_ci_ms=[interval(x) for x in zip(*diffs)],
                faster=[sum(y>0 for y in x) for x in zip(*diffs)])


def audit(args):
    base=[]
    sources={}
    for label in args.baselines:
        path=pointer(args.output,label)
        bf=read(path)
        assert bf['completed'] and bf["physical_devices"]==[2*args.board,2*args.board+1]
        assert len(bf["fixed"])==12 and len(bf["natural"])==6
        assert all(r["output_token_sha256"]==bf["trajectory_sha256"] for r in bf["fixed"])
        assert bf["setup"]["graph"]=="FULL_DECODE_ONLY"
        base.append(bf)
        sources[label]=sha256(path.read_bytes()).hexdigest()
    bf_ms=medians([timing(t) for b in base for t in b["fixed"]])
    natural_bf=medians([timing(t) for b in base for t in b["natural"]])
    result=dict(board=args.board,bf16_natural_ms=natural_bf,baselines=[medians([timing(t) for t in b["fixed"]]) for b in base],
                bf16_fixed_ms=bf_ms,sources=sources,experiments={})
    for lab in args.runs:
        path=pointer(args.output,lab)
        data=read(path)
        sources[lab]=sha256(path.read_bytes()).hexdigest()
        check_cfg(data,args.board)
        assert data["completed"] and not data["pv"].get("trace_only")
        assert not data["pv"].get("token_writer",{}).get("debug")
        assert not data["pv"].get("observe_segments") and not data["pv"].get("fia",{}).get("trial")
        if data["pv"].get("fia"):
            assert all(all(w["typed_steps"] > 0 for w in s["guard"]["host_workers"]) for s in data["samples"])
        assert data["host_modes"]==["arg_cache"] and data["prefill_swiglu_arms"]==["pipe8"]
        h=data["trajectory_sha256"]
        assert all(b["trajectory_sha256"]==h for b in base)
        assert all(data["config"][k]==b["setup"][k] for b in base for k in (
            "prefill_chunk","input_tokens","output_tokens","input_token_sha256","graph"))
        trials=data["samples"]
        assert len(trials)==24
        keys=trials[0]["order"]
        assert len(keys)==4 and set(keys)>={"frozen","guard","inner16"}
        assert set(permutations(keys))=={tuple(z["order"]) for z in trials}
        rows={k:[timing(z[k]) for z in trials] for k in keys}
        route={}
        for k in keys:
            checks=[proof(z[k],data["pv"],k,h) for z in trials]
            assert all(c==checks[0] for c in checks)
            route[k]=checks[0]
        m={k:medians(x) for k,x in rows.items()}
        rel={k:[a/b for a,b in zip(bf_ms,v)] for k,v in m.items()}
        gap=m["guard"][2]-bf_ms[2]/1.5
        result["experiments"][lab]=dict(
            trajectories=h,n_pairs=len(trials),per_rank_calls=route,
            times_ms=m,vs_bf16=rel,remaining_ms=gap,
            guard_vs={k:compare(rows[k],rows["guard"]) for k in keys if k!="guard"},
            warmups=len(data["warmups"]),ms=rows,variant=data["pv"].get("fusion_policy"),
            kv=data["pv"]["fusion"]["calibration"])
        if data["pv"].get("natural_timing"):
            free=data["free_output"]
            subset=["frozen","orbit8" if "orbit8" in keys else "int8","guard"]
            assert len(free)==6 and {tuple(z["order"]) for z in free}==set(permutations(subset))
            values={}
            for k in subset:
                for batch in free:
                    x=batch[k]
                    assert not x["fixed_decode_workers"] and x["output_token_sha256"]
                    assert proof(x,data["pv"],k,x["output_token_sha256"])==route[k]
                values[k]=[timing(batch[k]) for batch in free]
            natural={k:medians(v) for k,v in values.items()}
            result["experiments"][lab]["free_output"]=dict(n=6,ms=values,times_ms=natural,
                vs_bf16={k:[a/b for a,b in zip(natural_bf,v)] for k,v in natural.items()})
            print(lab,"natural",[round(v,3) for v in natural["guard"]],round(natural_bf[2]/natural["guard"][2],4))
        print(lab, "BF16", [round(y,3) for y in bf_ms], "gap",round(gap,2))
        for k in keys:
            print(k,[round(y,3) for y in m[k]],[round(y,4) for y in rel[k]])
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--board",type=int,required=True)
    cli.add_argument("--baselines",nargs="+",required=True)
    cli.add_argument("--runs",nargs="+",required=True)
    cli.add_argument("--save",type=Path,required=True)
    args=cli.parse_args()
    obj=audit(args)
    args.save.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
