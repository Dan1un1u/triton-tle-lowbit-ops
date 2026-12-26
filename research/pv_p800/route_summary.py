"""Create de-identified error summaries and check aggregation conventions."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def routes(frames):
    assert set(frames)==set(map(str,range(48)))
    assert min(x["nbank"] for x in frames.values())>=32
    labels=set(frames["0"]["metrics"])
    assert all(set(x["metrics"])==labels for x in frames.values())
    out={}
    for k in sorted(labels):
        values=[frames[str(i)]["metrics"][k] for i in range(48)]
        losses=[math.sqrt(row[0]/row[1]) for row in values]
        err,base,covered,work,worst=zip(*values)
        out[k]=dict(global_l2=math.sqrt(sum(err)/sum(base)),mean_l2=mean(losses),
                    max_l2=max(losses),worst_bank_l2=max(worst),within=sum(x<.01 for x in losses),
                    fraction=sum(covered)/sum(work))
    return dict(metrics=out,layers=48,
                selected_rows=64*sum(x["nbank"] for x in frames.values()),
                unrepaired_rows=sum(x["nvalid"] for x in frames.values()),
                full_workload_fallback_tiles=sum(x["repaired_tiles"] for x in frames.values()))


def reduced(root):
    def collect(tag):
        return json.loads((root/tag).read_bytes())
    def digest(tag):
        return hashlib.sha256((root/tag).read_bytes()).hexdigest()
    def quality(tag):
        d=collect(tag)
        return dict(dataset="subset of shard 0; diagnostic only",completed=d.get("completed",False),
                    sha256=digest(tag),rows=[dict(i=r["index"],wall_s=r["wall_s"],pre=r["prefill_s"],
                    dec=r["decode_s"],windows=r["prefill_repair_copy"]["windows"],
                    correct=r["score"]["correct"]) for r in d["samples"]])
    trial=collect("fast2/calibration.json")
    for row in trial.values():
        base=row["4"]
        assert base["same_order"] and base["matches_plan"] and base["same_anchor"]
    guard=dict(vary_16k_mass=trial)
    for run in ["fast2","mass1f"]:
        rows=collect(run+"/guard-map.json")
        guard[run]={i:r for i,r in rows.items() if r["tiles"]>0}
    life={run:collect(run+"/lifetime.json") for run in ["mass1f","mass1r"]}
    assert life["mass1f"]["bytes_held_by_cycles"]>0 and life["mass1r"]["bytes_held_by_cycles"]==0
    assert life["mass1f"]["measures"][-1][1]==10
    assert all(x[1]==0 for x in life["mass1r"]["measures"])
    return dict(guard=guard,lifetime=life,
                old=quality("fast2/results/calib.json"),adjusted=quality("mass1f/results/s12.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    source=args.root/"fast2/abc.json"
    summary=routes(json.loads(source.read_bytes()))
    summary["source_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
    args.output.mkdir(exist_ok=True)
    for name,obj in [("abc",summary),("guard",reduced(args.root))]:
        (args.output/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
