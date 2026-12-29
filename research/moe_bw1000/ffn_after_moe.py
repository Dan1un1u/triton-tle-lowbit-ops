"""M98. Decode post-expert residual, row codes and following fused QKV.
Only the post-expert boundary changes. All 47 distinct layers and every step
are checked against the recorded production output, independently of timing.
"""
from pathlib import Path
import hashlib
import json
import torch
import triton
import triton.language as tl

from bench_five import paired
from ffn_round import _bf
from ffn_isa import inspect
from moe_next import binary_id
from moe_replay import integer_mm
from norm_qkv import _hidden_linear
from o_replay import fingerprint


@triton.jit
def _after_moe(X,R,Gamma,W,WS,Out,Residual,Codes,Scale,
               N:tl.constexpr, EARLY:tl.constexpr, FINITE:tl.constexpr, METHOD:tl.constexpr,
               PLANES:tl.constexpr=1, FACTOR:tl.constexpr=1.):
    pid=tl.program_id(0)
    i=tl.arange(0,2048)
    col=pid*N+tl.arange(0,N)
    j=tl.arange(0,256)
    weights=W.to(tl.pointer_type(tl.int32))+col[:,None]*512+j[None,:]
    if EARLY==2:
        first=tl.load(weights)
        second=tl.load(weights+256)
    if PLANES==1:
        incoming=tl.load(X+i).to(tl.float32)
    else:
        tl.static_assert(PLANES==2 or PLANES==4 or PLANES==8)
        left=tl.load(X+i)
        right=tl.load(X+2048+i)
        if PLANES>=4:
            other=tl.load(X+4096+i)
            last=tl.load(X+6144+i)
            if PLANES==8:
                extra0=tl.load(X+8192+i)
                extra1=tl.load(X+10240+i)
                extra2=tl.load(X+12288+i)
                extra3=tl.load(X+14336+i)
                left=left+right
                right=other+last
                other=extra0+extra1
                last=extra2+extra3
            left=left+right
            right=other+last
        incoming=((left+right)*FACTOR).to(tl.bfloat16).to(tl.float32)
    z=incoming+tl.load(R+i).to(tl.float32)
    g=tl.load(Gamma+i).to(tl.float32)
    if EARLY<2:
        first=tl.load(weights)
    if EARLY==1:
        second=tl.load(weights+256)
    inv=tl.rsqrt(tl.sum(z*z,0)*(1./2048)+1.e-6)
    y=_bf(z*inv,FINITE).to(tl.float32)
    h=_bf(y*g,FINITE).to(tl.float32)
    peak=tl.max(tl.abs(h),0)
    ratio=h*(127./tl.where(peak>0.,peak,1.))
    q=tl.maximum(-127.,tl.minimum(127.,ratio))
    code=(q+12582912.).to(tl.int32,bitcast=True)-0x4b400000
    scale=peak*(1./127.)
    if pid==0:
        tl.store(Residual+i,_bf(z,FINITE))
        if Codes is not None:
            tl.store(Codes+i,code.to(tl.int8))
            tl.store(Scale,scale)
    a,b=tl.split(tl.reshape(code,(1024,2)))
    if METHOD==0:
        xy=(a&255)|((b&255)<<8)
        lo,hi=tl.split(tl.reshape(xy,(512,2)))
        packed=lo|(hi<<16)
    else:
        c,d=tl.split(tl.reshape(a,(512,2)))
        e,f=tl.split(tl.reshape(b,(512,2)))
        # v_perm selects bytes low-to-high from the second operand first.
        mask=tl.full((512,),0x04000400,tl.int32)
        lower=tl.inline_asm_elementwise("v_perm_b32 $0, $2, $1, $3",
           constraints="=v,v,v,v",args=[c,e,mask],dtype=tl.int32,is_pure=True,pack=1)
        upper=tl.inline_asm_elementwise("v_perm_b32 $0, $2, $1, $3",
           constraints="=v,v,v,v",args=[d,f,mask],dtype=tl.int32,is_pure=True,pack=1)
        packed=tl.inline_asm_elementwise("v_perm_b32 $0, $2, $1, $3",
           constraints="=v,v,v,v",args=[lower,upper,tl.full((512,),0x05040100,tl.int32)],
           dtype=tl.int32,is_pure=True,pack=1)
    x0,x1=tl.split(tl.trans(tl.reshape(packed,(2,256))))
    if EARLY==0:
        second=tl.load(weights+256)
    acc=tl.inline_asm_elementwise("v_dot4_i32_i8 $0, $1, $2, $3",constraints="=v,v,v,v",
        args=[first,x0[None,:],tl.full((N,256),0,tl.int32)],dtype=tl.int32,is_pure=True,pack=1)
    acc=tl.inline_asm_elementwise("v_dot4_i32_i8 $0, $1, $2, $3",constraints="=v,v,v,v",
        args=[second,x1[None,:],acc],dtype=tl.int32,is_pure=True,pack=1)
    sw=tl.load(WS+col).to(tl.float32)
    yout=tl.sum(acc,1).to(tl.float32)*scale*sw
    tl.store(Out+col,_bf(yout,FINITE))


OPTIONS=dict(mirror=(16,0,False,0),finite=(16,0,True,0),both=(16,1,True,0),
             first=(16,2,True,0),perm=(16,1,True,1),wide=(32,1,True,0))


def call(case,name,check=False,info=None,*,out_buffer=None,res_buffer=None,record=None):
    x,r,g,w,ws,_=case
    out=x.new_empty((1,5120)) if out_buffer is None else out_buffer
    res=torch.empty_like(x) if res_buffer is None else res_buffer
    c=torch.empty_like(x,dtype=torch.int8) if check else None
    s=x.new_empty((1,),dtype=torch.float32) if check else None
    args=x,r,g,w,ws,out,res,c,s
    opts=dict(num_warps=4,num_stages=1,enable_fp_fusion=False)
    if name=="s296":
        k=_hidden_linear[(320,)](*args,16,True,256,**opts)
    else:
        opts0=OPTIONS[name]
        k=_after_moe[(5120//opts0[0],)](*args,*opts0,**opts)
    if info is not None: info.update(fingerprint(k))
    if record is not None: record.append(k)
    return (out,res,c,s) if check else (out,res)


def mse(x,y):
    return torch.linalg.vector_norm((x.float()-y.float()).flatten(1),dim=1)/torch.linalg.vector_norm(
                      y.float().flatten(1),dim=1).clamp_min(1e-20)


def testdata(cases):
    ix=json.loads((cases/"index.json").read_bytes())
    cert=ix["decode"]["hidden"]
    path=cases/"after-moe.pt"
    assert cert["layers"]==47 and cert["steps"]==127 and cert["bytes"]==path.stat().st_size
    dg=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b""): dg.update(buf)
    assert dg.hexdigest()==cert["sha256"]
    rows=torch.load(path,map_location="cpu",weights_only=True)
    assert sorted(rows)==list(range(1,48))
    return {i:{k:t.to("cuda") for k,t in v.items()} for i,v in rows.items()},cert["production"]


def view(d,t):
    return d["x"][t:t+1],d["res"][t:t+1],d["gamma"],d["w"],d["ws"],{}


def check_rows(rows,names,r):
    handles={}
    def outputs(case,name,diagnostic):
        ptr=[] if (name,diagnostic) not in handles else None
        ans=call(case,name,diagnostic,record=ptr)
        if ptr is not None: handles[name,diagnostic]=ptr[0]
        return ans

    diff={n:torch.zeros((6,),dtype=torch.int64,device="cuda") for n in names}
    stats=[]
    for layer,d in rows.items():
        # Direct S296 codes give the exact contract inputs to integer_mm.
        # Also compute independent PyTorch RMSNorm and codes, preserving the
        # separate BF16 rounds and reporting all reduction-order differences.
        truth=(d["proj"],d["rout"])
        batch=[view(d,t) for t in range(127)]
        collect=lambda name,chk:tuple(torch.cat(q) for q in zip(
            *(outputs(b,name,chk) for b in batch),strict=True))
        base=collect("s296",True)
        assert all(torch.equal(x,y) for x,y in zip(base[:2],truth,strict=True))
        total=d["x"].float()+d["res"].float()
        assert torch.equal(total.bfloat16(),truth[1])
        unit=(total*torch.rsqrt(total.square().mean(1,keepdim=True)+1.e-6)).bfloat16()
        norm=(unit.float()*d["gamma"].float()).bfloat16().float()
        mx=norm.abs().amax(1,keepdim=True)
        safe=torch.where(mx>0,mx,1.)
        q=(norm*(127./safe)).round().clamp(-127,127).to(torch.int8)
        def projection(code,scale):
            products=integer_mm(code,d["w"])*scale.reshape(-1,1)*d["ws"].float().reshape(1,-1)
            return products.bfloat16()
        ref=projection(q,mx*(1./127.))
        joint=mse(truth[0],ref)
        exact=mse(truth[0],projection(*base[2:]))
        stats.append(dict(layer=layer,max_l2=float(joint.max()),max_step=int(joint.argmax()),
                          py_codes=int((q!=base[2]).sum()),py_scale=int((mx.reshape(-1)*(1./127.)!=base[3]).sum()),
                          projection_max_l2=float(exact.max())))
        for n in names:
            cast=collect(n,True) if n!="s296" else base
            plain=collect(n,False)
            terms=[(x.view(torch.uint8)!=y.view(torch.uint8)).sum()
                   for x,y in zip((*cast,*plain),(*base,*truth),strict=True)]
            diff[n]+=torch.stack(terms)
    r["checks"]={n:d.tolist() for n,d in diff.items()}
    r.update(rows=47*127,reference_by_layer=stats,
             eligible=[n for n in names if not any(r["checks"][n])])
    for n in names:
        tr=handles[n,False]
        r["binaries"][n]=binary_id(tr)
        r["isa"][binary_id(tr)["sha256"]]=inspect(tr)
    print("M98",r["checks"],max(a["max_l2"] for a in stats),flush=True)
    assert "s296" in r["eligible"]


def study(cases,r,args):
    rows,real=testdata(cases)
    names=["s296",*OPTIONS]
    r.update(control="s296",diagnostic=True,options=OPTIONS,us_per_layer={})
    check_rows(rows,names,r)
    assert real["hash"]==r["binaries"]["s296"]["sha256"]
    r["production"]=real
    assert max(a["projection_max_l2"] for a in r["reference_by_layer"])<.01
    def save(): Path("ffn-hidden.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    save()
    for t in (0,43,126):
        def replay(name):
            result=[]
            for d in rows.values():
                result.extend(call(view(d,t),name))
            return tuple(result)
        trial,outs=paired({n:lambda name=n:replay(name) for n in r["eligible"]},
                            rounds=r["rounds"],burst=args.burst)
        truth=tuple(d[k][t:t+1] for d in rows.values() for k in ("proj","rout"))
        for got in outs.values():
            assert all(torch.equal(x,y) for x,y in zip(got,truth,strict=True))
        r["tests"].append(dict(site=t,hidden=trial))
        r["us_per_layer"][t]={n:v/47 for n,v in trial["median_us"].items()}
        print("M98",t,r["us_per_layer"][t],flush=True)
        save()
    r["verified"]=True
    save()
