"""Paired quality only for the compatibility run. No speed or native claims."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from alerts85 import write_new
from audit import read
from native85 import LOCK, OPTIONS
from proof_chain import sha
from stage35 import SIZES, bootstrap, stat, validate

HERE=Path(__file__).resolve().parent


def check_compat(path):
    h,r=read(path)
    assert h["arm"]=="vendor-w8a8" and h.get("int8_compatibility")==dict(
        registration="s5000-int8-diag-v1",native=False,adapter_sha256=sha(HERE/"dispatch85.py"))
    assert h["options"]==dict(OPTIONS,worker_extension_cls="research.s5000_pv.natural.NaturalWorker")
    assert not any(h.get(k) for k in ("paired","three_way","step_audit","repeat_input",
                                      "crossover","protected","scan","layer_audit","retrieval57"))
    assert h["first"]==0 and h["warmup"]==4 and h["count"]==len(r)==384
    lock=json.loads(LOCK.read_bytes())
    assert [h[k] for k in ("vllm","torch","triton")]==[lock["image"]["vllm"],lock["image"]["torch"],"3.6.0"]
    d=h["dispatch"]
    assert d["rank"]==0 and d["graph_classes"]==["MUSAGraph"]
    assert d["attention_impls"]=={"FlashAttentionImpl":48}
    assert d["linear_kernels"]=={"TritonInt8ScaledMMLinearKernel":96}
    assert d["linear_schemes"]=={"CompressedTensorsW8A8Int8":96}
    assert d["quant_methods"]["CompressedTensorsW8A8Int8MoEMethod"]==48
    assert not any(k in d for k in ("pv","ingress","previous"))
    ids=(HERE/"request_ids.txt").read_text().splitlines()
    assert [x["input_hash"] for x in r]==ids and len(set(ids))==384
    assert Counter(a["domain"] for a in r)==SIZES["stage"]
    for i,x in enumerate(r):
        assert i==x["index"] and x["mode"]=="frozen"  # No project PV override in this engine
        assert x["worker"]==dict(rank=0,replaced=0,graph_replays=127)
        assert x["correct"] in (0,1) and 0<=x["response_tokens"]<=128
        assert re.fullmatch("[0-9a-f]{64}",x["output_hash"])
        if x["domain"]=="lookup":
            assert x["fields"] in {j/8 for j in range(9)}
        else:
            assert 0<=x["token_f1"]<=1
    return h,r


def analyze(compat,bf16,frozen,candidate,reps=20000,seed=261227):
    if not __debug__:
        raise RuntimeError("Assertions required")
    head,control=check_compat(compat)
    sources=dict(compat=compat,bf16=bf16,frozen=frozen,candidate=candidate)
    arms={"compat":control}
    for key,expected,mode in (("bf16","bf16","frozen"),("frozen","portable","frozen"),
                              ("candidate","portable","candidate")):
        meta,rows=validate(sources[key],"stage")
        assert meta["arm"]==expected and meta["mode"]==mode
        assert all(meta[k]==head[k] for k in ("gpu","vllm","torch"))
        if key=="candidate":
            assert meta["active_fp8"]==135 and meta["active_fp16"]==57
            assert not any("budget_limit" in x["worker"]["pv"] for x in rows)
        for a,b in zip(control,rows,strict=True):
            assert a["input_hash"]==b["input_hash"] and a["domain"]==b["domain"]
        arms[key]=rows
    tab=np.array([[[100*float(x.get(key,0)) for key in ("correct","token_f1","fields")]
                   for x in group] for group in arms.values()]).transpose(1,0,2)
    assert np.isfinite(tab).all()
    groups={k:np.array([r["domain"]==k for r in control]) for k in SIZES["stage"]}
    means=np.array([tab[mask].mean(0) for mask in groups.values()])
    samples=bootstrap(tab,groups,reps,seed)
    metrics={"domain_macro_EM":(means[:,:,0].mean(0),samples[:,:,:,0].mean(0))}
    for j,domain in enumerate(groups):
        for c in (0,2 if domain=="lookup" else 1):
            metric=domain+"_"+("EM","token_F1","field_hit")[c]
            metrics[metric]=(means[j,:,c],samples[j,:,:,c])
    obj=dict(native=False,quality_only=True,gpu=head["gpu"],n=len(control),groups=SIZES["stage"],
             reps=reps,seed=seed,dispatch=head["dispatch"],compatibility=head["int8_compatibility"],
             sources={k:dict(name=p.name,sha256=sha(p)) for k,p in sources.items()},
             quality={},vs_compat_pp={},paired_EM_counts={})
    for i,key in enumerate(arms):
        obj["quality"][key]={k:stat(y[i],s[:,i]) for k,(y,s) in metrics.items()}
        if i:
            obj["vs_compat_pp"][key]={k:stat(y[i]-y[0],s[:,i]-s[:,0]) for k,(y,s) in metrics.items()}
            d=tab[:,i,0]-tab[:,0,0]
            obj["paired_EM_counts"][key]={k:dict(won=int((d[m]>0).sum()),lost=int((d[m]<0).sum()),
                                                  tied=int((d[m]==0).sum())) for k,m in groups.items()}
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("compat","bf16","frozen","candidate","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    result=analyze(a.compat,a.bf16,a.frozen,a.candidate)
    write_new(a.out,result)
    print("Non-native diagnostic. Candidate minus compatible INT8 in percentage points")
    print(json.dumps(result["vs_compat_pp"]["candidate"],indent=2))
