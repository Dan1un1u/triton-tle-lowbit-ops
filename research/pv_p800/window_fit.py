"""Bound the exposure achievable with one transition to S8 and one back.

No scored inputs. Fit three prompt families, test on two others. Also report a
separate 5-family development fit. A length must pay back two transitions.
Every shorter tested length at the same start must pass for a cap to be used.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

TRAIN=("base","memo","program")
CHECK=("stream","repeat")
ALL=TRAIN+CHECK
SLOTS=96


def load(root,universe=ALL):
    files={k:root/(k+".json") for k in universe}
    digests={n:sha256(p.read_bytes()).hexdigest() for n,p in files.items()}
    data=[json.loads(p.read_bytes()) for p in files.values()]
    for s in data:
        assert set(map(int,s["rows"]))==set(range(96,192)) and s["banks"]==32
        assert s["lengths"]==data[0]["lengths"]
    axes={int(k):[(1,0)]+list(map(tuple,v)) for k,v in data[0]["lengths"].items()}
    assert axes[38][:1]==axes[25][:1] and set(axes[25])<=set(axes[38])
    blocks={}
    for slot in range(SLOTS):
        n=25 if slot<48 else 38
        batch=[s["rows"][str(96+slot)] for s in data]
        count=np.array([[q["rows"] for q in row] for row in batch])
        energy=np.array([[q["energy"] for q in row] for row in batch])
        cost=np.array([[[0.]+q["loss"] for q in row] for row in batch])
        assert np.isfinite(cost).all() and np.all(cost>=0.) and np.all(energy.sum(1)>0)
        blocks[slot]=(axes[n],count,energy,cost)
    return blocks,digests


def envelope(batch,domains,prefix,limit,cap,universe=ALL):
    ids=[universe.index(k) for k in domains]
    choices=[z for z in batch[0][0] if not prefix or z[0]==1]
    lengths=np.array([b for a,b in choices])
    indiv=[]
    norm=[]
    for keys,size,en,cost in batch:
        energy=en[ids]
        values=cost[ids][:,:,[keys.index(key) for key in choices]].copy()
        for i,(pos,n) in enumerate(choices):
            if i and pos==choices[i-1][0]:
                values[:,:,i]=np.maximum(values[:,:,i],values[:,:,i-1])
        values[:,:,1:]=np.where(size[ids,:,None]>=1024,values[:,:,1:],1.e40)
        indiv.append(values/np.maximum(energy[:,:,None],1.e-20))
        norm.append(values/energy.sum(axis=1,keepdims=True)[:,:,None])
    head=np.concatenate(indiv)
    rel=np.concatenate(norm)
    options=[]
    for h in range(4):
        eligible=(head[:,h].max(axis=0)<=cap**2)&(rel[:,h].max(axis=0)<=limit**2)
        # Among placements of the same length minimize worst normalized cost.
        picks=[]
        for exposure in sorted(set(lengths[eligible])):
            ids=np.where(eligible&(lengths==exposure))[0]
            score=(rel[:,h,ids].max(axis=0)/limit**2+
                   head[:,h,ids].max(axis=0)/cap**2)
            picks.append(ids[int(score.argmin())])
        options.append(picks)
    order=np.stack(np.meshgrid(*options,indexing="ij"),axis=-1).reshape(-1,4)
    cost=sum(rel[:,h,order[:,h]] for h in range(4)).max(0)
    ok=cost<=limit**2
    service=(lengths[order]-0.7*(lengths[order]>0)).sum(1)
    # One control value per KV head and layer, same for all query windows.
    j=np.argmax(np.where(ok,service-0.01*cost/limit**2,-1.e10))
    assert ok[j]
    return [choices[k] for k in order[j]]


def fit(data,cohort,shared,prefix,limit,cap,universe=ALL):
    cues=[]
    for i in range(48 if shared else 96):
        pools=[data[i],data[i+48]] if shared else [data[i]]
        cues.append(envelope(pools,cohort,prefix,limit,cap,universe))
    return cues*2 if shared else cues


def score(data,cues,universe=ALL):
    summary={}
    for offset in (0,48):
        starts=Counter()
        observed=[]
        service=[]
        for idx in range(offset,offset+48):
            choices,sizes,energy,cost=data[idx]
            plan=cues[idx]
            event=sum(cost[:,h,choices.index(key)] for h,key in enumerate(plan))
            observed.append((event,energy.sum(1)))
            starts.update(t for t,n in plan if n)
            service.extend(n for _,n in plan)
        e,d=np.array(observed).transpose(1,0,2)
        l2=np.sqrt(e/d)
        ctx={"mean_caps":np.mean(service).item(),"transition_pairs":len(service)-service.count(0),
             "starts":dict(starts)}
        for i,k in enumerate(universe):
            ctx[k]={"pooled":np.sqrt(e[:,i].sum()/d[:,i].sum()).item(),
                    "worst":l2[:,i].max().item(),"over1":np.flatnonzero(l2[:,i]>=.01).tolist()}
        summary[24576 if offset==0 else 32768]=ctx
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    blocks,digests=load(args.root)
    records=dict(digests=digests,training=TRAIN,extra=CHECK,policies={})
    for train in (TRAIN,ALL):
        for limit,cap in ((.005,.008),(.0065,.01)):
            for joint in (True,False):
                for initial in (True,False):
                    name=f"{len(train)}-{int(limit*1.e4)}-"+("common" if joint else "split")+("-front" if initial else "-offset")
                    table=fit(blocks,train,joint,initial,limit,cap)
                    result=score(blocks,table)
                    records["policies"][name]=dict(table=table,summary=result)
                    print(name,[(round(r["mean_caps"],2),sum(len(r[k]["over1"]) for k in CHECK))
                                for r in result.values()])
    args.out.write_bytes((json.dumps(records,allow_nan=False,separators=(",",":"))+"\n").encode())


if __name__=="__main__":
    main()
