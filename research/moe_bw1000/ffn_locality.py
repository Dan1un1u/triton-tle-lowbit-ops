"""M16-17. Controlled reuse perturbations. NOT valid model routes or speed scores."""
import json
from pathlib import Path
import torch
from bench_five import paired
from moe_next import binary_id
import ffn_ops as ops


def push(r):
    Path("ffn-locality.json").write_text(json.dumps(r,allow_nan=False)+"\n")


def prefill(paths,r,args,load):
    r.update(diagnostic=True,meaning="same S296 HSACO, synthetic affinity and balanced assignments",
             projection_sites=192)
    for path in paths:
        x=load(path)
        stamp={}
        real=ops.maps(x["counts"])
        ops.gate(x,real,stamp)
        assert torch.equal(ops.down(x["mid"],x["scale"],x["dw"],x["dws"],real,stamp),x["down"])
        for k,h in stamp.items(): assert binary_id(h)==r["reference"][k]
        i=torch.arange(65536,dtype=torch.long,device=x["x"].device)
        # Three bijections on 65536 route indices; same eight reads per token.
        permutations={"real":x["order"],"run8192":(i%8192)*8+i//8192,"group8":i}
        for v in permutations.values(): assert torch.equal(v.sort().values,i)
        g,_=paired({k:lambda j=v:ops.gate(dict(x,order=j),real)
                    for k,v in permutations.items()},rounds=r["rounds"],burst=args.burst)
        print("gather",x["call"],g["median_us"],flush=True)
        # Every controlled shape uses exactly 512 active M128 tiles.
        meta={}
        for count in (128,32,8,1):
            c=torch.zeros_like(x["counts"])
            c[:count]=65536//count
            meta[str(count)]=ops.maps(c)
            assert int((meta[str(count)][-1]<128).sum())==512
        result={"site":x["call"],"gather":g}
        for name in ("gate","down"):
            def compute(m):
                if name=="gate": return ops.gate(x,m)
                return ops.down(x["mid"],x["scale"],x["dw"],x["dws"],m)
            fn={"live":lambda:compute(real)}
            fn.update({k:lambda obj=v:compute(obj) for k,v in meta.items()})
            timing,values=paired(fn,rounds=r["rounds"],burst=args.burst)
            if name=="down": assert torch.equal(values["live"],x["down"])
            result[name]=timing
            del values
            print("reuse",name,x["call"],timing["median_us"],flush=True)
        r["tests"].append(result)
        push(r)
    r["verified"]=True
    push(r)


def decode(cases,paths,plan,r,args):
    from ffn_decode import decode_rows,candidate,gate,load_tail,down
    from ffn_native import sha
    for name,h in plan["decode"].items(): assert sha(Path(name+".so"))==h
    post,h=load_tail()
    assert h==plan["decode"]["down_tail"]
    g,lib=candidate()
    rows=decode_rows(cases,paths)
    sub=[rows[l,i] for i in (0,43,86,126) for l in (0,12,24,47)]
    r.update(diagnostic=True,meaning="same known-id GEMV, repeated physical expert ids",
             library=lib,base_tail=h,batch=len(sub))
    work={}
    for count in (8,4,2,1):
        work[str(count)]=[dict(x,ids=x["ids"].reshape(-1)[:count].repeat(8//count)) for x in sub]
    for x in work["8"]:
        y,_,_=gate(x,1,g)
        assert torch.equal(y,x["gates"]) and torch.equal(down(x,post),x["output"])
    for name in ("gate","tail"):
        def trial(batch):
            if name=="gate":
                return tuple(gate(x,1,g)[0] for x in batch)
            return tuple(down(x,post) for x in batch)
        rec,ys=paired({k:lambda b=v:trial(b) for k,v in work.items()},
                      rounds=r["rounds"],burst=args.burst)
        rec["us_per_layer"]={k:v/len(sub) for k,v in rec["median_us"].items()}
        print("decode replications",name,rec["us_per_layer"],flush=True)
        r[name]=rec
        del ys
    r.update(verified=True)
    push(r)
