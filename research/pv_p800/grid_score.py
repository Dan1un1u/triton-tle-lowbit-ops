"""Does reusing the template reduce real first-use cost?

Match the same 96 prompts on four independent engine starts on one P800.
Within each block subtract the whole-window control from row selection.
Across blocks, the disk cache is intentionally either new or reused. These
are blocked runs, not a randomized between-process experiment.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from factorial_score import audit, summarize
from evidence import read, dispatch_sample, METRICS

RUNS=("targeted","bound")
CACHE=("factorial","factorialwarm")
ARM_NAMES=("fp_full","int_full","fp_rows","int_rows")


def quantiles(x):
    return dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.percentile(x,95)),
                p99=float(np.percentile(x,99)),maximum=float(x.max()))


def source(path,want_bound):
    rec,times=audit(path)
    data=read(path)
    assert tuple(rec["arms"])==ARM_NAMES and rec["targeted_threshold"]==8
    assert times.shape==(96,4,3)
    output=[]
    for i in range(96):
        four=data["samples"][4*i:4*i+4]
        one=[]
        for row in sorted(four,key=lambda r:(r["experiment_targeted"],r["experiment_policy"])):
            plan=dispatch_sample(row)
            on=bool(row["experiment_targeted"])
            assert bool(plan.get("bind_rows"))==(on and want_bound)
            one.append((row["output_token_sha256"],row.get("repair_targeted"),row["prefill_repair_copy"]["windows"]))
        output.append(one)
    return rec,times,output


def census(path,source_hash):
    d=read(path)
    assert d["source"]==source_hash
    ret={}
    for tag,row in d["table"].items():
        assert row["files"]==sum(len(g) for g in row["dispatch"].values())
        assert all(len(k)==64 for k in row["dispatch"])
        assert row["unique"]==len(row["dispatch"])
        ret[tag]={k:row[k] for k in ("files","shapes","unique")}
    return ret


def compare(tgt,bound):
    report=dict(axes=RUNS,caches=CACHE,arms=ARM_NAMES,metrics=METRICS,
                settings={},matches={},effects={})
    base=None
    by_setting={}
    controls={}
    ledgers={}
    for label,root in zip(RUNS,(tgt,bound)):
        stamp=read(root/"case.json")
        assert stamp["case"]==label and ("--bind-rows" in stamp["options"])==(label=="bound")
        for tag in CACHE:
            name=label+("_reuse" if tag.endswith("warm") else "_new")
            rec,times,ids=source(root/"run"/"results"/(tag+".json"),label=="bound")
            assert stamp["board"]==rec["board"]
            inputs=[(r["input"],r["task"]) for r in rec["records"]]
            key=(rec["board"],rec["binary"],inputs)
            if base is None:
                base=key
                report["board"],report["k640"]=key[:2]
                report["ordered_inputs"]=sha256(json.dumps(inputs).encode()).hexdigest()
            assert key==base
            ledgers[name]=ids
            by_setting[name]=times*1000
            data=dict(source=rec["source"],revision=stamp["commit"],preheat=rec["preheat"],
                      score=rec["correct"],summary={},savings={},prefill_ms=by_setting[name][:,:,0].tolist())
            for j,arm in enumerate(ARM_NAMES):
                y=by_setting[name][:,j,0]
                data["summary"][arm]=dict(prefill_ms=quantiles(y),requests_above_4s_prefill=int((y>4000).sum()),
                    wall_ms=quantiles(by_setting[name][:,j,2]),repairs=sum(r["arms"][j]["targeted"]for r in rec["records"]))
            for k,record in summarize(times).items():
                data["savings"][k.replace("merge","row_selection")]=record
            if tag=="factorial":
                data["cache"]=census(root/"cache-cold.json",rec["source"])
            report["settings"][name]=data
            controls[name]=by_setting[name][:,:2,:]-by_setting[name][:,2:,:]
    for left,right in (("targeted_new","targeted_reuse"),("bound_new","bound_reuse"),
                       ("targeted_new","bound_new"),("targeted_reuse","bound_reuse")):
        same=[]
        for j in range(4):
            x=[e[j]for e in ledgers[left]]
            y=[e[j]for e in ledgers[right]]
            same.append(dict(equal_outputs=sum(a[0]==b[0] for a,b in zip(x,y)),
                             equal_protection=sum(a[1:]==b[1:] for a,b in zip(x,y))))
        pair=left+"-"+right
        report["matches"][pair]=same
        # Positive = the second setting saves more time on row selection.
        gap=controls[right]-controls[left]
        report["effects"][pair]={key:dict(mean_ms=g.mean(0).tolist(),median_ms=np.median(g,0).tolist())
                                 for key,g in (("fp_pv",gap[:,0]),("mixed_pv",gap[:,1]))}
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("targeted",type=Path)
    p.add_argument("bound",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    data=compare(a.targeted,a.bound)
    for tag,d in data["settings"].items():
        k=d["savings"]["row_selection_after_pv"]["prefill_s"]
        print(tag,"mean / median saved ms",round(k["mean"],3),round(k["median"],3),
              "requests over 4s",[s["requests_above_4s_prefill"] for s in d["summary"].values()])
    a.out.write_bytes((json.dumps(data,allow_nan=False,separators=(",",":"))+"\n").encode())
