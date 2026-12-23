"""Match disjoint QA inputs, preserve the task-specific units and paired counts.

Use only after running score.py for each candidate. Macro and pooled exact
match are descriptive supplements. Neither substitutes for the four tasks.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import random

from campaign import SETS, parts
from score import check_cfg, paired, pointer, read, score


def contrast(a,b):
    out=paired(a,b)
    if set(a+b)<={0,1}:
        out["both_correct"]=sum(x and y for x,y in zip(a,b))
    return out


def tables(groups, comparisons):
    modes=sorted(groups)
    keys=sorted(groups[modes[0]])
    assert all(sorted(groups[m])==keys for m in modes)
    metrics={}
    for attribute in sorted(groups[modes[0]][keys[0]]):
        factors=8 if attribute=="fields" else 1
        vals={m:[groups[m][k][attribute] for k in keys] for m in modes}
        res=dict(n=len(keys)*factors,rate={m:fmean(a) for m,a in vals.items()})
        if attribute!="token_f1":
            res["count"]={m:round(sum(a)*factors) for m,a in vals.items()}
        res["comparisons"]={f"{m}_minus_{ref}":contrast(vals[ref],vals[m]) for m,ref in comparisons}
        metrics[attribute]=res
    return metrics


def squad_clusters(folder):
    trials = read(pointer(folder,"n-squad"))["tasks"]
    assert all(len(x["length_bin"]) >= 16 for x in trials)
    groups = {z["input_sha"]:z["length_bin"][:16] for z in trials}
    assert len(groups)==len(trials) and 1<len(set(groups.values()))<len(groups)
    return groups


def cluster_units(items,cluster):
    grouped={}
    for k in sorted(items):
        value,count=grouped.get(cluster[k],(0,0))
        grouped[cluster[k]]=(value+items[k],count+1)
    return list(grouped.values())


def resample_groups(units,rng):
    # Draw documents uniformly with replacement. A selected source contributes
    # *all* its questions each time. Reweight by the resulting question count.
    sums,counts=zip(*rng.choices(units,k=len(units)))
    return sum(sums)/sum(counts)


def by_source(groups,comparisons,cluster,n=5000):
    rows=groups["squad"]
    keys=sorted(rows["native"])
    assert keys and set(keys)<=set(cluster)
    sources=Counter(cluster[k] for k in keys)
    out=dict(documents=len(sources),questions=len(keys),largest=max(sources.values()),
             stratified={},squad={})
    for m,ref in comparisons:
        name=f"{m}_minus_{ref}"
        out["stratified"][name]=stratified(groups,m,ref,n,cluster)
        out["squad"][name]={}
        for field in ("correct","token_f1"):
            delta={k:100*(rows[m][k][field]-rows[ref][k][field]) for k in keys}
            units=cluster_units(delta,cluster)
            rng=random.Random(3911)
            draw=sorted(resample_groups(units,rng) for _ in range(n))
            out["squad"][name][field]=dict(pp=fmean(delta.values()),
                interval=[draw[int(.025*n)],draw[int(.975*n)-1]])
    return out


def stratified(groups,m,ref,n=5000,cluster=None):
    # Each request is one unit, including a document with eight fields.
    changes=[]
    squad_index=None
    for ds,rows in groups.items():
        assert set(rows[m])==set(rows[ref])
        a=[rows[m][k]["correct"]-rows[ref][k]["correct"] for k in sorted(rows[m])]
        if cluster and ds=="squad":
            squad_index=len(changes)
            units=cluster_units(dict(zip(sorted(rows[m]),a)),cluster)
        changes.append(a)
    rng=random.Random(881)
    totals=[len(a) for a in changes]
    macro=[]
    pooled=[]
    for _ in range(n):
        sums=[len(a)*resample_groups(units,rng) if j==squad_index
              else sum(rng.choices(a,k=len(a))) for j,a in enumerate(changes)]
        macro.append(fmean(t/k for t,k in zip(sums,totals))*100)
        pooled.append(sum(sums)*100/sum(totals))
    def ci(v):
        v.sort()
        return [v[int(n*.025)],v[int(n*.975)-1]]
    return dict(macro_pp=fmean(fmean(a) for a in changes)*100,
                pooled_pp=sum(sum(a) for a in changes)*100/sum(totals),
                macro_ci=ci(macro),pooled_ci=ci(pooled))


def policy(config):
    """Remove just the local tuning result digest, retaining all code and selected modes.

    The pilot is still signed in the raw per-board report. Two boards can use
    the same measured, checked binaries and flags with different pilot times.
    """
    if "reduction" not in config or not config["reduction"][-2]:
        return config
    settings = list(config["reduction"])
    plan = settings[-2].copy()
    receipt = plan.pop("pilot", None)
    if receipt is not None:
        assert len(receipt) == 64 and len(bytes.fromhex(receipt)) == 32
    settings[-2] = plan
    return dict(config, reduction=settings)


def signature(report):
    cfg=report["pv"]
    dispatch=cfg.get("fusion_policy", {})
    variants={str(c):[p["sha"],p["recipe"]] for c,p in dispatch.get("series",{}).items()}
    reduction={}
    if cfg.get("verified_host"):
        reduction["binding"]=cfg["verified_host"]["build"]
    if cfg.get("reduction"):
        z=cfg["reduction"]
        reduction["reduction"]=[z["kind"],z["binaries"][z["kind"]],z["worker"],z["runtime"],z["tiles"],z["arithmetic"],z.get("fast",{}),z["audit"]]
        if "binding" in reduction:
            assert z["fast"]["pilot"]
            reduction=policy(reduction)
    if cfg.get("gate_math"):
        gate=cfg["gate_math"]
        reduction["swiglu"]={k:gate[k] for k in ("original","variant","binary","adapter")}
    return dict(**reduction,layers=cfg["float_layers"],orbit=dispatch.get("keep_orbit",[]),
                extra=dispatch.get("extra_fp",[]),fp16=dispatch.get("fp16_scores",False),
                calibration=cfg["fusion"]["calibration"],
                scales=cfg.get("fixed_kv",{}).get("scales",[]),variants=variants,
                controls=[cfg[k] for k in ("sha","mid_sha","inner_sha","inner_mid_sha")],
                slots=cfg.get("slot_tiles"),token=cfg.get("token_writer",{}).get("binary"),
                value=cfg.get("value_writer",{}).get("binary"))


def collect(folder,board,labels,sets):
    all_ids=set()
    groups={}
    configs={}
    refs={}
    identities=set()
    seen_dev=set()
    if (folder/"qaPilot.path").is_file():
        pilot=read(pointer(folder,"qaPilot"))
        seen_dev={z["input_token_sha256"] for z in pilot["retrieval"]}
        assert len(seen_dev)==64
    for ds in sets:
        rows=groups[ds]={}
        base="n-"+ds
        data=read(pointer(folder,base))
        identities.add(check_cfg(data,board,True))
        counts=sum(SETS[ds][2])
        ids={z["input_sha"] for z in data["tasks"]}
        assert len(ids)==len(data["tasks"])==counts and not (ids&all_ids)
        all_ids|=ids
        rows["native"]={z["input_sha"]:score(z,ds) for z in data["tasks"]}
        digest=sha256("".join(sorted(ids)).encode()).hexdigest()
        refs[base]=sha256(pointer(folder,base).read_bytes()).hexdigest()
        for name in labels:
            evidence=read(folder/(name+"-summary.json"))
            assert evidence["board"]==board and evidence["sources"][base]==refs[base]
            assert evidence["datasets"][ds]["inputs"]==digest
            assert name not in rows
            rows[name]={}
            for dataset,i,_ in parts():
                if ds!=dataset:
                    continue
                key=f"{name}-{ds}{i}"
                raw=pointer(folder,key).read_bytes()
                refs[key]=sha256(raw).hexdigest()
                assert refs[key]==evidence["sources"][key]
                loaded=json.loads(raw)
                identities.add(check_cfg(loaded,board))
                current=signature(loaded)
                assert current==configs.setdefault(name,current)
                for trial in loaded["retrieval"]:
                    k=trial["input_token_sha256"]
                    assert k not in rows[name] and k in ids
                    rows[name][k]=score(trial["guard"],ds)
                    if "a_table" in trial:
                        assert name=="projected" and loaded["pv"]["projected"]["paired"]
                        rows.setdefault("a_table",{})[k]=score(trial["a_table"],ds)
                    if name=="sync":
                        rows.setdefault("C8_A",{})[k]=score(trial["frozen"],ds)
                    if name=="fused" and "frozen" in trial:
                        rows.setdefault("C8_writer",{})[k]=score(trial["frozen"],ds)
            assert set(rows[name])==ids
    assert len(identities)==1
    return groups,configs,seen_dev,refs


def analyze(groups,comparisons):
    data={}
    for ds,rows in groups.items():
        data[ds]=tables(rows,comparisons)
    pooled={m:list(z["correct"] for dataset in groups.values() for z in dataset[m].values())
            for m in next(iter(groups.values()))}
    overall={m:dict(correct=sum(a),n=len(a),fraction=fmean(a),
                    macro=fmean(ds["correct"]["rate"][m] for ds in data.values()))
             for m,a in pooled.items()}
    return dict(tasks=data,exact=overall,
                paired={f"{m}_minus_{ref}":stratified(groups,m,ref) for m,ref in comparisons})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--board",type=int,required=True)
    parser.add_argument("--sets",nargs="+",choices=SETS,default=list(SETS))
    parser.add_argument("--labels",required=True,nargs="+")
    parser.add_argument("--save",required=True,type=Path)
    args=parser.parse_args()
    groups,configs,pilot,refs=collect(args.output,args.board,args.labels,args.sets)
    arms=list(next(iter(groups.values())))
    comparisons=[(m,"native") for m in arms if m!="native"]
    for m,ref in [("projected","a_table"),("sync","C8_A"),("sync","orig"),("final","sync"),("wide","final"),
                  ("wide","C8_A"),("final","C8_A"),("fused","wide"),("fused","C8_writer"),("fused","retained"),("retained","C8_writer"),
                  ("ordered","a_table"),("precise","wide"),("precise","a_table"),
                  ("ordered","precise"),("range","precise"),("range_ordered","ordered"),
                  ("range_ordered","range"),("range","a_table"),("bound","precise"),("bound","range"),("bound","ordered"),("tail9","plain4"),("bound9","bound")]:
        if m in arms and ref in arms:
            comparisons.append((m,ref))
    report=analyze(groups,comparisons)
    if "squad" in groups:
        report["by_source"]=by_source(groups,comparisons,squad_clusters(args.output))
    print("ALL",report["exact"],flush=True)
    if pilot:
        # The early table-only pilot used 16 questions per stratum. Never count
        # them twice. Show a sensitivity analysis omitting all of them.
        cut={ds:{m:{k:s for k,s in answers.items() if k not in pilot} for m,answers in rows.items()}
             for ds,rows in groups.items()}
        omitted=Counter({d:len(groups[d]["native"])-len(cut[d]["native"]) for d in groups})
        assert all(n==16 for n in omitted.values())
        report["without_pilot"]=analyze(cut,[(m,"native") for m in arms if m!="native"])
        report["pilot_excluded"]=dict(omitted)
    report.update(configs=configs,board=args.board,sources=refs)
    args.save.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
