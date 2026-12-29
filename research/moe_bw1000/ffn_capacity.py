"""M162. Separate usable occupancy from arithmetic on actual expert reads."""
from pathlib import Path
from hashlib import sha256
import ctypes as ct
import json
import re

import torch
from bench_five import paired
from ffn_decode import gate
from ffn_epilogue import dispatch
from ffn_native import library
from ffn_router import launch,bitdiff
from ffn_shared_dw import panel


def emitted(stem,sym):
    # Verify the assembly instructions, not the container file hash. The
    # diagnostic library has a different host wrapper and dynamic LDS launch.
    lines=Path(stem+".s").read_text().splitlines()
    i,=[n for n,x in enumerate(lines) if x.startswith("_Z") and sym in x and ":" in x]
    code=[]
    for line in lines[i+1:]:
        if line.startswith(".Lfunc_end") or ".amdhsa_kernel " in line:break
        row=line.split(";",1)[0].strip()
        if not row or row.startswith("."):continue
        row=re.sub(r"\.LBB\d+_","BB",row)
        code.append(" ".join(row.split()))
    assert len(code)>50 and any("s_endpgm" in s for s in code)
    return dict(instructions=len(code),assembly=sha256("\n".join(code).encode()).hexdigest())


def get(label,orig,report):
    stem="ffn_capacity_"+label
    mod,h=library(stem)
    name,symbol,threads,count={
        "gate":("ffn_rank","selected_mvILi2ELi0ELi0ELi4E",128,768),
        "tail":("ffn_tail","tail16ILi60ELi4ELi5ELi0E",512,128)
    }[label]
    expected=emitted(name,symbol)
    assert emitted(stem,symbol)==expected,(label,"device code differs")
    fn=getattr(mod,label+"_capacity")
    fn.restype,fn.argtypes=orig.restype,orig.argtypes
    capacity=getattr(mod,label+"_blocks")
    capacity.restype,capacity.argtypes=ct.c_int,[ct.c_int,ct.POINTER(ct.c_int)]
    rows={}
    test={}
    previous=None
    for kb in (0,4,8,12,16,20,24,28,32,36):
        z=ct.c_int()
        rc=capacity(kb*1024,ct.byref(z))
        assert rc==0 and z.value>0,(label,rc,z.value)
        limit=z.value
        assert previous is None or previous>=limit
        previous=limit
        rows[kb]=dict(blocks=limit,wave_capacity=limit*threads//64)
        test.setdefault(limit,kb)
    assert len(test)>=2
    report["limits"][label]=dict(**expected,library=h,by_extra_KiB=rows,
                                grid=count,threads=threads,kib=list(test.values()))
    return fn,list(test.values())


def probe(rows,old,fused,tail,report,args):
    report.update(limits={},diagnostic=True,capacity_checks={},capacity_curve={})
    gf,gpad=get("gate",fused,report)
    tf,tpad=get("tail",tail,report)
    report["capacity_libraries"]={k:x["library"] for k,x in report["limits"].items()}
    weights={i:panel(rows[i,0]["dw"],60)for i in (0,12,24,47)}
    data={i:dict(d,dw=weights[i[0]])for i,d in rows.items()}
    def g(d,b,x=None):
        return gate(d,10 if b is None else 1000+1024*b,fused if b is None else gf,x)
    def t(d,b,z=None):
        return dispatch(old,tail if b is None else tf,d,64 if b is None else 1000+1024*b,triple=z)
    def combine(d,gk,tk):
        a=launch(d["norm_x"],d["residual"],d["gamma"],d["router_w"],"early_finite")
        return t(d,tk,g(d,gk,a[2:]))
    sampled=[(l,u)for u in (0,43,86,126)for l in (0,12,24,47)]
    for label,values in [("gate",gpad),("tail",tpad)]:
        for pad in values:
            err=torch.zeros(4,dtype=torch.long,device="cuda")
            for d in data.values():
                if label=="gate":
                    z=g(d,pad)
                    for j,k in enumerate(("gates","ids","prob")):err[j]+=bitdiff(z[j],d[k])
                    y=t(d,None,z)
                else:
                    y=t(d,pad)
                err[3]+=bitdiff(y,d["output"])
            result=err.tolist()
            report["capacity_checks"][label+str(pad)]=result
            assert not any(result),result
    configs={"production":(None,None),"same":(0,0)}
    configs.update({"gate"+str(x):(x,0) for x in gpad[1:]})
    configs.update({"tail"+str(x):(0,x) for x in tpad[1:]})
    for label in ("gate","tail","chain"):
        if label=="gate":
            def branch(d,x):return g(d,x)[0]
            choices={"production":None,**{"pad"+str(x):x for x in gpad}}
        elif label=="tail":
            def branch(d,x):return t(d,x)
            choices={"production":None,**{"pad"+str(x):x for x in tpad}}
        else:
            def branch(d,x):return combine(d,*x)
            choices=configs
        calls={key:lambda x=arg:tuple(branch(data[i],x) for i in sampled)
               for key,arg in choices.items()}
        q,z=paired(calls,rounds=report["rounds"],burst=args.burst)
        for ys in z.values():
            for i,y in zip(sampled,ys,strict=True):
                assert not bitdiff(y,data[i]["gates" if label=="gate" else "output"]).item()
        q["us_per_layer"]={k:v/len(sampled)for k,v in q["median_us"].items()}
        report["capacity_curve"][label]=q
        print("M162",label,q["us_per_layer"],flush=True)
    report.update(verified=True)
    Path("ffn-capacity.json").write_text(json.dumps(report,allow_nan=False)+"\n")
