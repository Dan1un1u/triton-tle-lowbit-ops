"""M59. Measure independent and combined Decode changes with real router inputs."""
import json
from pathlib import Path

import torch
from bench_five import paired
from ffn_decode import decode_rows, load_tail, candidate, gate, prepare
from ffn_epilogue import dispatch, pytorch
from ffn_native import library, sha
from ffn_router import launch, bitdiff
from moe_replay import l2
from norm_router import fingerprint


MODES=("s296","r","g","t","rg","rt","gt","rgt")
ORDER=("Hidden","Residual","Code","Scale","Logits","Gate","ID","Prob","Out","Mid","Step")


def build():
    base=prepare()
    old,down=load_tail()
    g,key=candidate()
    mod,h=library("ffn_tail")
    tail=mod.ffn_tail
    tail.argtypes,tail.restype=old.argtypes,old.restype
    return (base,old,g,tail),dict(ffn_rank=key,ffn_tail=h)


def execute(d,mode,fn,stamp=None,diagnose=False):
    base,old,g,tail=fn
    norm=launch(d["norm_x"],d["residual"],d["gamma"],d["router_w"],
                "early_finite" if "r" in mode else "s296",stamp=stamp)
    triple=gate(d,10 if "g" in mode else 0,g if "g" in mode else base,norm[2:])
    output=dispatch(old,tail,d,18 if "t" in mode else 31,check=diagnose,triple=triple)
    if diagnose: return (*norm,*triple,*output)
    return output


@torch.no_grad()
def study(cases,paths,plan,r,args):
    from ffn_isa import inspect
    for name,h in plan["decode"].items(): assert sha(Path(name+".so"))==h
    fn,libs=build()
    rows=decode_rows(cases,paths)
    stamp={}
    status=dict(verified=False,contracts=r["contracts"],study=r["study"],index=r["index"],
                ref=r["ref"],bus=r["bus"],libraries=libs,baseline=plan["decode"],
                count=len(rows),order=ORDER,checks={},modes=MODES,rounds=r["rounds"],burst=args.burst)
    assert len(rows)==508

    def save(): Path("ffn-dec-pair.json").write_text(json.dumps(status,allow_nan=False)+"\n")

    ref={}
    err=[]
    for idx,d in rows.items():
        z=execute(d,"s296",fn,stamp,True)
        for result,orig in zip(z[2:9],(d["x"][:1],d["xs"][:1],d["logits"],d["gates"],
                                      d["ids"],d["prob"],d["output"]),strict=True):
            assert torch.equal(result,orig.reshape_as(result))
        y,v=pytorch(d)
        err.append((idx,l2(z[8],y),l2(z[9].float()*z[10][:,None],v)))
        ref[idx]=z
    worst={k:max(err,key=lambda x:x[j]) for j,k in [(1,"output"),(2,"product")]}
    status.update(reference=worst)
    assert max(max(x[1:]) for x in err)<.01
    for mode in MODES[1:]:
        bad=torch.zeros(len(ORDER),dtype=torch.long,device="cuda")
        unlogged=torch.zeros((),dtype=torch.long,device="cuda")
        for idx,d in rows.items():
            values=execute(d,mode,fn,stamp,True)
            for j,(x,y) in enumerate(zip(values,ref[idx],strict=True)):
                bad[j]+=bitdiff(x,y)
            normal=execute(d,mode,fn,stamp,False)
            unlogged+=bitdiff(normal,ref[idx][8])
        delta=bad.tolist()+[unlogged.item()]
        status["checks"][mode]=delta
        print("paired stages",mode,delta,flush=True)
        save()
        assert not any(delta),mode
    status.update(routers={k:fingerprint(v) for k,v in stamp.items()},
                  isa={k:inspect(v) for k,v in stamp.items()})
    sub=[(l,i) for i in (0,43,86,126) for l in (0,12,24,47)]
    def rotate(mode):
        return lambda:tuple(execute(rows[idx],mode,fn) for idx in sub)
    info,outputs=paired({k:rotate(k) for k in MODES},rounds=r["rounds"],burst=args.burst)
    for values in outputs.values():
        for v,i in zip(values,sub,strict=True):
            assert not bitdiff(v,ref[i][8]).item()
    status.update(times=info,sites=sub,us_per_layer={k:v/len(sub) for k,v in info["median_us"].items()},
                  verified=True)
    print("Decode joint",status["us_per_layer"],flush=True)
    save()
