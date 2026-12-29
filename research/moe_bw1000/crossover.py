"""Diagnostic M155. Separate capture identity from Prefill history.

Positive differences below denote time saved. Crossover samples are taken
after, and kept out of, the standard paired measurement and all selections.
"""
import argparse
from pathlib import Path
from statistics import fmean
from tally import read, split, sha, save
from graph_drift import extract


def contrast(rows):
    """Four cells indexed by 2*prefill_arm + graph_slot. Times in ms."""
    assert len(rows)==16 and all(len(v)==4 and min(v)>0 for v in rows)
    control,graph,prefill,both=map(fmean,zip(*rows))
    p=(control-prefill+graph-both)/2
    g=(control-graph+prefill-both)/2
    interaction=(control-graph)-(prefill-both)
    assert abs(p+g-(control-both))<1.e-6
    return dict(cells=[control,graph,prefill,both],prefill_effect=p,slot_effect=g,
                interaction=interaction,saved=control-both,
                four_prompt_slot_effects=[
                    fmean((a-b+c-d)/2 for a,b,c,d in rows[i:i+4]) for i in range(0,16,4)])


def analyze(folder):
    runs,plan=split(folder/"requests.json")
    source=folder/"ffn-crossover.json"
    item=read(source)
    assert len(runs)==2 and plan["dev_crossover"] and not plan.get("panel")
    assert item["verified"] and item["diagnostic"] and item["matched"]==len(item["rows"])==64
    arms=list(runs)
    assert arms==["s296","p_u1+cross"]
    assert all(x["natural"] and len(x["samples"])==16 for x in runs.values())
    by_case=[]
    for index in range(16):
        seq=item["rows"][4*index:4*index+4]
        assert [x["cell"] for x in seq]==[(index+q)%4 for q in (0,1,3,2)]
        for x in seq:
            p,g=divmod(x["cell"],2)
            assert x["prompt"]==index and x["slot"]==g and x["arm"]==arms[p]
            assert x["replays"]==127
            assert x["graph"]==runs[arms[g]]["samples"][index]["audit"]["ffn_graph"]
        by_case.append(sorted(seq,key=lambda x:x["cell"]))
    report=dict(diagnostic=True,study=plan["study"]["source"],control=plan["dev_crossover"],
                stage=sha(folder/"requests.json"),observations=sha(source),phase_ms={},
                candidate_first=plan["candidate_first"],matched=item["matched"])
    for key in ("prefill_s","decode_s","wall_s"):
        stat=contrast([[x[key]*1000 for x in row] for row in by_case])
        stat["timed_saved"]=1000*(fmean(x[key] for x in runs[arms[0]]["samples"])-
                                  fmean(x[key] for x in runs[arms[1]]["samples"]))
        report["phase_ms"][key]=stat
    report["traces"]={}
    for i in range(3):
        name=runs[arms[0]]["samples"][i]["domain"]
        report["traces"][name]=extract(folder,prompt=i)
    assert set(report["traces"])=={"hotpot","squad","lookup"}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    x=analyze(a.folder)
    save(a.out,x)
    for name,d in x["phase_ms"].items():
        print(name,[round(d[k],3) for k in ("timed_saved","saved","prefill_effect","slot_effect","interaction")])
    for k,z in x["traces"].items():
        print(k,round(z["edited_sum_ms"],3),round(z["untouched_sum_ms"],3))
