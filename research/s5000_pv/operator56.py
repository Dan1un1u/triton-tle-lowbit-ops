"""Paired replay uncertainty on the original common-boundary 8K/32K op."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

from stage35 import stat


def compare(path,reps=20000,seed=44):
    data=json.loads(path.read_bytes())
    groups=data["raw_ms"]
    assert data["layer"]==47 and data["context"]==32768
    assert data["meta_reuse_checked"] and len({len(v) for v in groups.values()})==1
    raw=np.array(list(groups.values()),float).T
    assert np.isfinite(raw).all() and raw.min()>0 and len(raw)>=15
    med=np.median(raw,axis=0)
    assert np.allclose(med,list(data["median_ms"].values()))
    names=list(groups)
    # Replays are paired round by round, not pooled across prompts.
    rng=np.random.default_rng(seed)
    draws=rng.integers(len(raw),size=(reps,len(raw)))
    revised="post_encoder" in data
    if revised:
        assert len(raw)==108 and len(groups)==9
        # Adjacent rounds rotate forward then back over the same nine paths.
        pairs=rng.integers(len(raw)//2,size=(reps,len(raw)//2))
        draws=(pairs[...,None]*2+np.arange(2)).reshape(reps,len(raw))
    boot=np.median(raw[draws],axis=1)
    def active(key):
        ix=names.index(key)
        return {name:dict(speed=stat(med[j]/med[ix],boot[:,j]/boot[:,ix]),
                          wins=int((raw[:,ix]<raw[:,j]).sum()))
                for j,name in enumerate(names) if not name.startswith("pv")}
    result=dict(card=data["gpu"],n=len(raw),reps=reps,seed=seed,
                routes_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ms={name:stat(med[j],boot[:,j]) for j,name in enumerate(names)},
                recalibrate=active("pv"),reuse=active("pv_reuse"))
    if revised:
        for key,alt in (("pv","pv_legacy"),("pv_reuse","pv_legacy_reuse")):
            j,k=names.index(key),names.index(alt)
            result[key+"_refinement_ms"]=stat(med[j]-med[k],boot[:,j]-boot[:,k])
        result["pair_unit"]="forward_reverse"
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    doc=compare(a.input)
    a.out.write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
    print(doc["recalibrate"]["fp16_gather"])
