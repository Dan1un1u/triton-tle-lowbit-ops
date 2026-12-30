"""M81. Keep the BF16 Router result compact. Change only the INT8 pitch."""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_isa import inspect
from moe_next import binary_id
from ffn_width import _wide
from ffn_candidate import mapped,restore
from ffn_native import bucket
from ffn_post import inputs
from ffn_prefill_router import score,select,check_route,mismatch
import ffn_ops as ops


@triton.jit
def _rmsnorm_pitch(X,Residual,Gamma,Codes,Scale,Updated,Y,
                   WIDTH:tl.constexpr,EPS:tl.constexpr,Pitch:tl.constexpr):
    row=tl.program_id(0)
    c=tl.arange(0,WIDTH)
    t=row*WIDTH+c
    total=tl.load(X+t).to(tl.float32)+tl.load(Residual+t).to(tl.float32)
    tl.store(Updated+t,total.to(tl.bfloat16))
    rho=tl.rsqrt(tl.sum(total*total,axis=0)*(1./WIDTH)+EPS)
    unit=(total*rho).to(tl.bfloat16).to(tl.float32)
    y=(unit*tl.load(Gamma+c).to(tl.float32)).to(tl.bfloat16)
    tl.store(Y+t,y)
    v=y.to(tl.float32)
    maximum=tl.max(tl.abs(v),axis=0)
    q=v*(127./tl.where(maximum>0.,maximum,1.))
    q=tl.maximum(-127.,tl.minimum(127.,q))
    a=((q+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
    tl.store(Codes+row*Pitch+c,a)
    tl.store(Scale+row,maximum*(1./127.))


def normalize(x,residual,gamma,pitch,ptr=None,launcher=None):
    assert pitch in (2048,2112)
    y=torch.empty_like(x)
    r=torch.empty_like(x)
    a=x.new_empty((8192,pitch),dtype=torch.int8)
    s=x.new_empty((8192,),dtype=torch.float32)
    k=(launcher or _rmsnorm_pitch)[(8192,)](x,residual,gamma,a,s,r,y,2048,1.e-6,pitch,
                               num_warps=4,enable_fp_fusion=False)
    if ptr is not None: ptr["rms"]=k
    return y,r,(a,s)


def produce(x,w,sx,sw,order,packet,pitch,third,ptr=None):
    assert x.shape in ((8192,pitch),(8192,2048)) and x.stride()==(pitch,1)
    y=x.new_empty((65536,768),dtype=torch.bfloat16)
    obj=_wide[(639*6,)](x,w,sx,sw,order,packet,y,True,False,64,third,
                         0 if pitch==2112 else 1,num_warps=8,num_stages=2,enable_fp_fusion=False)
    if ptr is not None: ptr["gate"]=obj
    return y


def trial(paths,r,args,load,oracle,check):
    from portable.rmsnorm import rmsnorm_bf16
    r.update(diagnostic=True,control="tier61",meaning="Only the INT8 plane receives +64B pitch. No standalone repack.")
    modes=dict(tier61=(0,True),plain=(2048,True),pad64=(2112,True),
               wide=(2048,False),wide_pad64=(2112,False))
    def save(): Path("ffn-pitch.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        x,b,g,w=inputs(d)
        truth=oracle(d)
        row=dict(site=d["call"],checks={})
        reg=ops.maps(d["counts"])
        t=mapped(reg,"tier61")[2]
        expected=ops.gate(d,reg)
        def norm(pitch,ptr=None):
            if pitch==0:
                return rmsnorm_bf16(x,g,1.e-6,residual=b,quantize=True)
            return normalize(x,b,g,pitch,ptr)

        def chain(pitch,third,full=False):
            y,u,(a,s)=norm(pitch)
            weight,ids=select(score(y,w,"base"))
            order,cnt,inv,*maps=bucket(ids,2)
            h=produce(a,d["w"],s,d["ws"],order,maps[2],pitch or 2048,third)
            c,step=ops.encode(h)
            if not full: return c,step
            down=restore(c,step,d["dw"],d["dws"],maps,"tier61")
            return c,step,down,ops.merge(down,weight,inv,d["factor"])

        calls={k:{} for k in ("norm","gate","norm_to_code","norm_to_mix")}
        for name,(pitch,third) in modes.items():
            ptr={}
            y,u,(a,s)=norm(pitch,ptr)
            st=check_route(score(y,w,"base"),d)
            assert st["exact"] and mismatch(y,d["gate_input"])==0
            assert not mismatch(u,(x.float()+b.float()).bfloat16())
            assert not mismatch(a[:,:2048],d["x"]) and not mismatch(s,d["xs"].reshape(-1))
            def gate(a=a,s=s,p=pitch,q=third,stamp=None):
                return produce(a,d["w"],s,d["ws"],d["order"],t,p or 2048,q,stamp)
            if pitch==2112: a[:,2048:].fill_(-128)
            assert not mismatch(gate(stamp=ptr),expected)
            if pitch==2112: a[:,2048:].fill_(127)
            assert not mismatch(gate(),expected)
            for k,obj in ptr.items():
                key=binary_id(obj)
                assert r["binaries"].setdefault(name+"_"+k,key)==key
                if key["sha256"] not in r["isa"]: r["isa"][key["sha256"]]=inspect(obj)
            report=check(d,truth,chain(pitch,third,True))
            assert report["ok"] and report["exact"],report
            row["checks"][name]=dict(**report,routing=st,
                                        padding_bytes=(pitch-2048)*8192 if pitch else 0)
            if third:
                def norm_view(p=pitch):
                    v,r0,(z,t0)=norm(p)
                    return v,r0,z[:,:2048],t0
                calls["norm"][name]=norm_view
            calls["gate"][name]=gate
            calls["norm_to_code"][name]=lambda p=pitch,h=third:chain(p,h)
            calls["norm_to_mix"][name]=lambda p=pitch,h=third:chain(p,h,True)
        for key,entries in calls.items():
            trials,raw=paired(entries,rounds=r["rounds"],burst=args.burst)
            for name,q in raw.items():
                if key=="norm":
                    assert not mismatch(q[0],d["gate_input"]) and not mismatch(q[2],d["x"])
                    assert not mismatch(q[1],u) and not mismatch(q[3],d["xs"].reshape(-1))
                elif key=="gate": assert not mismatch(q,expected)
                else:
                    assert not mismatch(q[0],d["mid"])
                    assert not mismatch(q[1],d["scale"])
                    if key=="norm_to_mix":
                        assert not mismatch(q[2],d["down"]) and not mismatch(q[3],d["out"])
            print("M81",d["call"],key,trials["median_us"],flush=True)
            row[key]=trials
            del raw,q
        r["tests"].append(row)
        save()
        del d,truth,expected,calls
    r["verified"]=True
    save()
