"""Fit a conservative coverage table. Scored downstream cases are out of scope.

The calibration split is fixed before loading the CPU summaries. Two held-out
prompt families are evaluated only after the budgets have been chosen. Energy
sums are over complete physical 64-row banks, not per-example ratio averages.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from itertools import product
import math

TRAIN=("live-tensors","calibrate-memo","calibrate-program")
UNSEEN=("calibrate-stream","calibrate-repeat")
COUNTS=(0,1,2,3,4,6,8,12,16,20,24)
# Conservative coverage layer cap, single KV-group cap, maximum panel count.
TARGETS=((.005,.007,4),(.0065,.009,8),(.0075,.012,16))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/lowbit_ops/backends/kunlun_p800/prefill"))
MARK="# Cross-domain coverage, see research/pv_p800/holdout.py."


def load(paths):
    result={}
    digests=[]
    for path in sorted(paths,key=lambda p:p.name):
        buf=path.read_bytes()
        digests.append(sha256(buf).hexdigest())
        data=json.loads(buf)
        assert data["banks"]==32 and data["seed"]==0 and data["counts"]==list(COUNTS[1:])
        for name,sub in data["rows"].items():
            rows=result.setdefault(name,{})
            for idx,row in sub.items():
                assert int(idx) not in rows
                assert len(row)==4 and [v["kv"] for v in row]==list(range(4))
                assert all(len(v["budgets"])==len(COUNTS)-1 and 0<=v["samples"]<=2048 for v in row)
                rows[int(idx)]=row
    assert set(result)==set(TRAIN+UNSEEN)
    assert all(set(t)==set(range(96,192)) for t in result.values())
    return result,digests


def prepare(frame):
    norm=sum(z["energy"] for z in frame)
    assert norm>0
    relative=[]
    single=[]
    for entry in frame:
        ev=[0]
        for rec in entry["budgets"]:
            assert rec[0]>=0 and math.isfinite(rec[0])
            # Fully repaired, undersampled and empty groups are not eligible.
            ev.append(max(rec[0],ev[-1]) if entry["samples"]>=1024 and entry["energy"]>0 else math.inf)
        relative.append([v/norm for v in ev])
        single.append([v/max(1.e-20,entry["energy"]) for v in ev])
    return relative,single


def propose(training):
    assert set(training)==set(TRAIN)
    policies=[[] for _ in TARGETS]
    for layer in range(48):
        dataset=[prepare(training[d][offset+layer]) for d in TRAIN for offset in (96,144)]
        for p,(limit,cap,max_count) in enumerate(TARGETS):
            ids=[[j for j,n in enumerate(COUNTS) if n<=max_count and
                   all(ind[h][j]<=cap*cap for _,ind in dataset)] for h in range(4)]
            best=None
            for picks in product(*ids):
                worst=max(sum(w[h][i] for h,i in enumerate(picks)) for w,_ in dataset)
                if worst>limit*limit:
                    continue
                choice=tuple(COUNTS[i] for i in picks)
                # A transition to integer and back is expensive, especially for one panel.
                objective=(sum(choice),-sum(n==1 for n in choice),-max(choice),-worst)
                if best is None or objective>best[0]:
                    best=(objective,choice)
            policies[p].append(best[1])
    return policies


def evaluate(rows,table):
    answer={}
    for name,source in rows.items():
        answer[name]={}
        for offset in (96,144):
            layers=[]
            groupwise=[]
            x=y=0.
            for layer,bounds in enumerate(table):
                data=source[offset+layer]
                energy=sum(q["energy"] for q in data)
                terms=[q["budgets"][COUNTS.index(c)-1][0] if c else 0.
                       for q,c in zip(data,bounds,strict=True)]
                layers.append(math.sqrt(sum(terms)/energy))
                groupwise.extend(math.sqrt(term/max(1.e-20,q["energy"])) for term,q in zip(terms,data))
                x+=sum(terms)
                y+=energy
            failures=[j for j,z in enumerate(layers) if z>=.01]
            answer[name][offset]=dict(l2=math.sqrt(x/y),worst=max(layers),
                     violations=len(failures),indices=failures,group_max=max(groupwise))
    return dict(average=sum(sum(r) for r in table)/192,histogram=dict(Counter(n for a in table for n in a)),
                estimates=answer)


def write_module(policies):
    lines=[MARK,"BY_PLAN += ("]
    for idx,rows in enumerate(policies,8):
        lines.append(f"    (  # Policy {idx}, calibration limit {TARGETS[idx-8][0]}")
        for j in range(0,48,4):
            lines.append("        "+", ".join(str(t) for t in rows[j:j+4])+",")
        lines.append("    ),")
    return "\n".join(lines+[")",""])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--module",type=Path)
    args=p.parse_args()
    from pv_caps import BY_PLAN
    root=args.runs/"ax2"
    frames,inputs=load(list(root.glob("ref64-*.json"))+list(root.glob("domain32-*.json")))
    policies=propose({name:frames[name] for name in TRAIN})
    choices={"two":[tuple(min(c,2) for c in row) for row in BY_PLAN[0]],
             "three":[tuple(min(c,3) for c in row) for row in BY_PLAN[0]],
             "five":BY_PLAN[4],**{str(i+8):v for i,v in enumerate(policies)}}
    for n in (1,2,4,8,16):
        choices[f"uniform{n}"]=[(n,)*4]*48
    results={label:evaluate(frames,caps) for label,caps in choices.items()}
    summary=dict(training=TRAIN,unseen=UNSEEN,inputs=inputs,targets=TARGETS,calibrated=policies,results=results)
    args.output.write_bytes((json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())
    if args.module:
        before=args.module.read_text().split(MARK)[0].rstrip()
        args.module.write_bytes((before+"\n\n"+write_module(policies)).encode())
    for label,values in results.items():
        print(label,round(values["average"],2),[(name,round(100*max(t["worst"] for t in pair.values()),3),
              sum(t["violations"] for t in pair.values())) for name,pair in values["estimates"].items()])
