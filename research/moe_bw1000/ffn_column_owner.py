"""M229. Four waves with single ownership of the K64 weight panel."""
import ctypes as ct
from pathlib import Path
import json
import re
import torch
from bench_five import paired
from ffn_candidate import mapped,project,restore
from ffn_compiler_ab import code_hash
from ffn_native import library,bucket,sha
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from ffn_isa import inspect
from ffn_issue_live import TWO_SLOT
from moe_next import binary_id
import ffn_ops as ops

# Extra space is reserved only to bound residency for a matched object.
CASES=dict(relay=(0,0),private24=(1,16384),private=(1,0),
           flip24=(2,8192),flip=(2,0),serial=(3,0),both=(4,0))
MODES=("issue",*CASES)


def setup():
    stem="ffn_column4"
    plan=json.loads(Path("ffn-plan.json").read_bytes())
    assert plan["overlay"]["ffn_mmac.hip"]==sha(Path("ffn_mmac.hip"))
    so,checksum=library(stem)
    fn=so.ffn_column4
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_void_p),ct.c_int,ct.POINTER(ct.c_int)]
    text=Path(stem+".s").read_text()
    pieces={}
    for item in text.split("; -- Begin function")[1:]:
        symbol=item.splitlines()[0].strip()
        if "column4" not in symbol:
            continue
        params=tuple(map(int,re.findall("Lb([01])E",symbol)))
        key=[(1,0,1),(0,0,1),(0,1,1),(0,0,0),(0,1,0)].index(params)
        assert key not in pieces
        regs,scratch,size=[int(re.search(r"; "+k+r": (\d+)",item)[1])
                           for k in ("NumVgprs","ScratchSize","LDSByteSize")]
        parts=dict(symbol=symbol,vgpr=regs,scratch=scratch,lds=size,
                   mmac=item.count("v_mmac_i32_16x16x32_i8"),
                   read=item.count("ds_read"),write=item.count("ds_write"),
                   barriers=item.count("s_barrier"))
        assert parts["mmac"]==112 and not scratch
        pieces[key]=parts
    assert len(pieces)==5
    limits={}
    for name,(mode,more) in CASES.items():
        out=(ct.c_int*4)()
        err=fn(None,mode,None,more,out)
        assert not err and out[3]>=1,(name,err,list(out))
        assert out[1]==pieces[mode]["lds"],(name,list(out))
        limits[name]=dict(vgpr=out[0],lds=out[1],local=out[2],reserve=more,blocks=out[3],
                          waves=out[3]*4,static=pieces[mode])
    build=json.loads(Path(stem+"-build.json").read_bytes())
    assert build["binary"]==checksum and build["isa"]==sha(Path(stem+".s"))
    return fn,dict(build=build,limits=limits)


def gate(a,p,key,fn,ptr=None):
    if key=="issue":
        return project(a,p,"p_issue",ptr)
    mode,more=CASES[key]
    y=a["x"].new_empty((65536,768),dtype=torch.bfloat16)
    inputs=(a["x"],a["w"],a["xs"],a["ws"],p[2],a["order"],y)
    pointers=(ct.c_void_p*len(inputs))(*(t.data_ptr() for t in inputs))
    rc=fn(torch.cuda.current_stream().cuda_stream,mode,pointers,more,None)
    if rc:
        raise RuntimeError(f"four-wave Gate failed {rc}")
    return y


def study(paths,report,args,load,oracle,check):
    assert report["rounds"]>=19 and args.burst==3
    fn,proof=setup()
    report.update(stage="M229",diagnostic=True,ownership=proof)
    for path in paths:
        d=load(path)
        ptr={}
        ref=oracle(d)
        a=prepare(d,"p_u1",{})
        a["dw"]=pack_checked(d["dw"],60)
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        row=dict(site=d["call"],checks={})
        assert a["x"].stride()==(2112,1)
        assert seq[2].shape==(639,) and seq[2].dtype==torch.int32
        for name,ty,n in (("w",torch.int8,128*1536*2048),("ws",torch.float32,128*1536),
                          ("xs",torch.float32,8192),("order",torch.int64,65536)):
            v=a[name]
            assert v.numel()==n and v.is_contiguous() and v.dtype==ty,(name,v.shape,v.stride(),v.dtype)
        base=gate(a,seq,"issue",fn,ptr)
        for key in MODES:
            h=gate(a,seq,key,fn)
            delta=(h.view(torch.int16)!=base.view(torch.int16)).sum().item()
            assert delta==0,(key,delta)
            c,s=ops.encode(h,ptr)
            y=restore(c,s,a["dw"],a["dws"],seq,"p_u1",ptr)
            z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
            err=check(d,ref,(c,s,y,z))
            assert err["exact"] and err["ok"],(key,err)
            row["checks"][key]=dict(err,product_diff=delta)
            del h,c,s,y,z
        def whole(key):
            order,_,inv,_,_,pack=bucket(d["ids"],2)
            tile=(None,None,pack)
            p=gate(dict(a,order=order),tile,key,fn)
            c,s=ops.encode(p)
            y=restore(c,s,a["dw"],a["dws"],tile,"p_u1")
            return ops.merge(y,d["weights"],inv,d["factor"])
        for name,call,target in (("gate",lambda k:gate(a,seq,k,fn),base),("from_topk",whole,d["out"])):
            rec,outs=paired({k:lambda k=k:call(k) for k in MODES},rounds=report["rounds"],burst=args.burst)
            assert all(torch.equal(t.view(torch.int16),target.view(torch.int16)) for t in outs.values())
            row[name]=rec
            del outs
        row["timed_output_exact"]=True
        print("M229",row["site"],row["gate"]["median_us"],row["from_topk"]["median_us"],flush=True)
        codes={k:code_hash(v.asm["hsaco"]) for k,v in ptr.items()}
        assert codes["gate"]==TWO_SLOT and report.setdefault("text",codes)==codes
        ids={k:binary_id(v) for k,v in ptr.items()}
        if not report["tests"]:
            report["binaries"]=ids
            report["isa"]={k:inspect(v) for k,v in ptr.items()}
        assert report["binaries"]==ids
        report["tests"].append(row)
        del a,d,base,ref
    report["verified"]=True
    with Path("ffn-column4.json").open("x") as f:
        json.dump(report,f,allow_nan=False)
