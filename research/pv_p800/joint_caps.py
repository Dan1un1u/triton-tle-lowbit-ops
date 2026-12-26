"""Budget P127 precision across the 24K and 32K history of a calibration request.

The reference and probes share the same K640 image, input and fallback rules.
Only the active length of the integer run is changed (0,1,2,3,4,6,8,12,16).
No natural evaluation request or answer enters the selection. Predicted errors
are *not* validation: rerun model inference and the independent Torch replay.
"""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

COUNTS = (0,1,2,3,4,6,8,12,16)
MASK = {2,4,10,14,22}
# Cap each layer and each of its four KV groups, in both prefill blocks.
# Costs use the worst SSE among all tested shorter prefixes.
LEVELS = ((.0055,.008),(.007,.0095),(.008,.012))
MARK = "# Calibration with both context lengths, see research/pv_p800/joint_caps.py."


def prepare(data):
    assert len(data["binary"]) == 64
    rows = data["rows"]
    assert {int(x) for x in rows} == set(range(96,192))
    errors={}
    for index,measure in rows.items():
        index=int(index)
        heads = measure["tuned_fp"]["per_head"]
        norms = [h[1] for h in heads]
        assert len(norms)==4 and min(norms)>0
        assert all(h[0]==0 for h in heads)
        energy=[[0.]*len(COUNTS) for _ in range(4)]
        baseline=measure["tuned_fp"]
        for i,c in enumerate(COUNTS[1:],1):
            obs=measure[f"tuned_-{c}"]
            assert obs["caps"]==[c]*4
            assert obs["direct"]==(index%48 not in MASK)
            assert math.isclose(sum(x[0] for x in obs["per_head"]),obs["pivot"][0],rel_tol=.001)
            assert math.isclose(sum(norms),obs["pivot"][1],rel_tol=.001)
            consistent=all(obs[k]==baseline[k] for k in ("tiles","windows","low","high"))
            for head,(sse,norm) in enumerate(obs["per_head"]):
                assert 0<=sse<math.inf and math.isclose(norm,norms[head],rel_tol=.001)
                # Do not combine runs that change protection counts.
                energy[head][i]=max(energy[head][i-1],sse if consistent else math.inf)
        errors[index]=(norms,energy)
    return errors


def choose(errors,layer,limit,group_limit):
    records=[errors[start+layer] for start in (96,144)]
    tables=[]
    for norms,energy in records:
        total=sum(norms)
        tables.append([[x/total for x in row] for row in energy])
    choices=[[j for j in range(len(COUNTS))
              if all(energy[h][j]<=norms[h]*group_limit**2 for norms,energy in records)]
              for h in range(4)]
    best=None
    for ids in product(*choices):
        risks=tuple(sum(t[h][j] for h,j in enumerate(ids)) for t in tables)
        if max(risks)>limit**2:
            continue
        caps=tuple(COUNTS[j] for j in ids)
        # Prefer fewer short transitions and lower worst risk for equal work.
        key=(sum(caps),-sum(0<c<3 for c in caps),-max(risks),-sum(risks))
        if best is None or key>best[0]:
            best=(key,caps,risks)
    assert best is not None
    return best[1],[math.sqrt(x) for x in best[2]]


def run(path):
    raw=path.read_bytes()
    data=json.loads(raw)
    inputs=prepare(data)
    summary=dict(calibration=hashlib.sha256(raw).hexdigest(),k640=data["binary"],
                 rows="96:192",available=COUNTS,ordered_layers=sorted(MASK),plans={})
    lines=[MARK,"BY_PLAN += ("]
    for index,(limit,group_limit) in enumerate(LEVELS,5):
        runs=[choose(inputs,layer,limit,group_limit) for layer in range(48)]
        values=[c for c,_ in runs]
        risk=[r for _,r in runs]
        avg=sum(map(sum,values))/(48*4)
        fraction=tuple(avg*640/(ctx-4095.5) for ctx in (24576,32768))
        summary["plans"][index]=dict(limit=limit,group_limit=group_limit,average=avg,
            prefix_coverage=fraction,estimated_limits=risk,caps=values)
        lines.append(f"    (  # layer <= {limit}, KV group <= {group_limit} on the calibration inputs")
        for i in range(0,48,4):
            lines.append("        "+", ".join(str(v) for v in values[i:i+4])+",")
        lines.append("    ),")
        print(index,round(avg,3),[round(x,5) for x in fraction],
              "active",sum(n>0 for c in values for n in c),"max",max(map(max,values)))
    return "\n".join(lines+[")",""]),summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("module",type=Path)
    p.add_argument("summary",type=Path)
    args=p.parse_args()
    extra,record=run(args.source)
    head=args.module.read_text().split(MARK)[0].rstrip()+"\n\n"
    args.module.write_bytes((head+extra).encode())
    args.summary.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
