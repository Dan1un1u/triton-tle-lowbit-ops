"""Is a constant saturation setting sufficient to enlarge robust INT8 regions?

For each layer and KV head, compare a fixed peak target, target per layer,
target per head, and a common interval feasible at both targets. Only the
historical seven unscored inputs are used. This is a finite calibration
problem, not a per-request guarantee or a latency prediction.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import runpy
import numpy as np

from interval_oracle import optimum, contexts, TRAIN
from window_fit import load

CRITERIA=dict(layer=.004,head=.006,rows=1024)
BASE=Path(__file__).resolve().parents[2]/"src/lowbit_ops/backends/kunlun_p800/prefill/pv_robust.py"


def select(data,other=None,both=False):
    choices,n,energy,cost=data
    if other is not None:
        alt,m,e,z=other
        assert choices==alt and (n==m).all() and np.allclose(energy,e,rtol=1.e-9)
        if both:
            cost=np.concatenate((cost,z),axis=0)
            energy=np.concatenate((energy,e),axis=0)
        else:
            cost=np.concatenate((cost,z[:,:,1:]),axis=2)
            choices=choices+alt[1:]
    allow=(cost<=energy[:,:,None]*CRITERIA["head"]**2).all(0)
    allow[:,1:]&=(n.min(0)>=CRITERIA["rows"])[:,None]
    charge=cost/(energy.sum(1)[:,None,None]*CRITERIA["layer"]**2)
    panels,pick=optimum([width for _,width in choices],charge.transpose(1,2,0),allow)
    return dict(panels=panels,indices=list(pick),windows=[choices[j] for j in pick])


def audit_plan(data,table):
    impact=[]
    for t,block in enumerate(data):
        choices,n,energy,cost=block
        words=[v>>(t//48*12)&4095 for v in table[t%48]]
        if sum(word&63 for word in words)<=2:
            words=[0]*4
        ix=[choices.index((1+(v>>6),v&63)) for v in words]
        assert np.all(n[:,np.array(ix)>0]>=CRITERIA["rows"])
        chosen=cost[:,np.arange(4),ix]
        head=np.sqrt(chosen/np.maximum(energy,1.e-20))
        layer=np.sqrt(chosen.sum(1)/energy.sum(1))
        impact.append(dict(loss=chosen.sum(1),energy=energy.sum(1),head=head,layer=layer))
    at=lambda key:np.stack([i[key]for i in impact])
    error=at("loss")
    energy=at("energy")
    heads=at("head")
    layers=at("layer")
    assert error.shape==energy.shape==(96,7)
    return dict(overall=float(np.sqrt(error.sum()/energy.sum())),
                max_layer=float(layers.max()),max_head=float(heads.max()),
                training_violations=int(((layers>CRITERIA["layer"]) |
                  (heads.max(2)>CRITERIA["head"])).sum()),
                inputs={tag:dict(l2=float(np.sqrt(error[:,j].sum()/energy[:,j].sum())),
                    worst_layer=float(layers[:,j].max()),worst_head=float(heads[:,j].max()))
                    for j,tag in enumerate(TRAIN)})


def report(root,ref):
    table=runpy.run_path(str(BASE))["ADDITIONAL"][26]
    record=dict(criteria=CRITERIA,training=list(TRAIN),source={},unchanged_windows={})
    variants=[]
    for target in (127,192):
        path=root/("g"+str(target))
        for tag in TRAIN:
            doc=json.loads((path/(tag+".json")).read_bytes())
            assert doc["target"]==target and doc["integer_dots"]
        items,digests=load(path,TRAIN)
        items=[items[slot] for slot in range(96)]
        variants.append(items)
        record["source"][target]=digests
        record["unchanged_windows"][target]=audit_plan(items,table)
    assert record["unchanged_windows"][127]["training_violations"]==0
    base,alternate=variants
    compare={k:[] for k in ("base","alt","per_layer","per_head","both")}
    for a,b in zip(base,alternate):
        pa=select(a)
        pb=select(b)
        joint=select(a,b)
        stable=select(a,b,True)
        joint["targets"]=[127 if i<len(a[0]) else 192 for i in joint["indices"]]
        assert joint["panels"]>=max(pa["panels"],pb["panels"])
        assert stable["panels"]<=min(pa["panels"],pb["panels"])
        across=dict(**(pa if pa["panels"]>=pb["panels"] else pb),
                    target=127 if pa["panels"]>=pb["panels"] else 192)
        for name,setting in zip(compare,(pa,pb,across,joint,stable)):
            compare[name].append(setting)
    record["fit"]={}
    for key,opts in compare.items():
        n=[item["panels"]for item in opts]
        record["fit"][key]=dict(optimum=contexts(n),sum=sum(n),
            after_minimum=sum(x for x in n if x>2),items=opts)
    archived=json.loads(ref.read_bytes())
    for key,region in record["fit"]["base"]["optimum"].items():
        assert region["per_layer"]==archived["constrained"][key]["per_layer"]
    return record


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("evidence",type=Path)
    a=p.parse_args()
    result=report(a.root,a.evidence/"oracle.json")
    for k,v in result["unchanged_windows"].items():
        print(k,*[v[n] for n in ("overall","max_layer","max_head","training_violations")])
    for k,v in result["fit"].items():
        print(k,v["sum"],v["after_minimum"])
    (a.evidence/"peak_envelope.json").write_bytes((json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode())
