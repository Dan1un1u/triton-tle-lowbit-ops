"""M37. Compress only the output of Down. Keep the projection's INT32 accumulator intact."""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl
from bench_five import paired
from moe_next import binary_id
import moe_replay
import ffn_ops as ops
import ffn_candidate as variant
from ffn_isa import inspect
from ffn_round import _bf
from ffn_codec import step8,mix


@triton.jit
def _zip(C,W,S,U,Packets,Y,Steps,G:tl.constexpr,E:tl.constexpr):
    pos=tl.program_id(0)
    word=tl.load(Packets+pos//16)
    if word!=0:
        base=word&65535
        n=word>>23
        i=tl.arange(0,128)
        src=base+tl.where(i<n,i,0)
        col=pos%16*128+tl.arange(0,128)
        e=(word>>16)&127
        a=C+src[:,None]*768+i[None,:]
        b=W+e*(2048*768)+col[None,:]*768+i[:,None]
        dot=tl.zeros((128,128),tl.int32)
        for j in range(0,768,128):
            dot=tl.dot(tl.load(a+j),tl.load(b+j),dot,out_dtype=tl.int32)
        sx=tl.load(S+src)
        sw=tl.load(U+e*2048+col)
        fp=_bf(dot.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
        grouped=tl.reshape(fp,(128,128//G,G))
        peak=tl.max(tl.abs(grouped),axis=2)
        if E:
            # Positive e6m2, 6 biased exponent bits and 2 explicit mantissa bits.
            up=tl.minimum(tl.maximum(peak*(1./127.),2.3283064365386963e-10),3758096384.)
            bits=(up.to(tl.int32,bitcast=True)+2097151)&-2097152
            encoded=(bits>>21)-380
            step=bits.to(tl.float32,bitcast=True)
            frac=grouped/step[:,:,None]
        else:
            m=tl.maximum(peak,8.271806125530277e-25)
            encoded=(m.to(tl.int32,bitcast=True)>>23)-6
            inv=((254-encoded)<<23).to(tl.float32,bitcast=True)
            frac=grouped*inv[:,:,None]
        bounded=tl.maximum(tl.minimum(frac,127.),-127.)
        code=(bounded+12582912.).to(tl.int32,bitcast=True).to(tl.int8)
        out=tl.reshape(code,(128,128))
        tl.store(Y+(base+i[:,None])*2048+col[None,:],out,i[:,None]<n)
        at=pos%16*(128//G)+tl.arange(0,128//G)
        tl.store(Steps+(base+i[:,None])*(2048//G)+at[None,:],encoded.to(tl.uint8),i[:,None]<n)


@triton.jit
def _sum8(Y,Steps,Weights,Order,Z,Factor:tl.constexpr,G:tl.constexpr,E:tl.constexpr):
    t=tl.program_id(0)
    token=t//8
    route=token*8+tl.arange(0,8)
    row=tl.load(Order+route)
    w=tl.load(Weights+route)
    col=t%8*256+tl.arange(0,256)
    raw=tl.load(Y+row[:,None]*2048+col[None,:])
    groups=t%8*(256//G)+tl.arange(0,256//G)
    q=tl.load(Steps+row[:,None]*(2048//G)+groups[None,:]).to(tl.int32)
    if E:
        s=((q+380)<<21).to(tl.float32,bitcast=True)
    else:
        s=(q<<23).to(tl.float32,bitcast=True)
    g=tl.reshape(raw,(8,256//G,G)).to(tl.float32)
    if E:
        # Reconstruct first, matching the explicit reference when s has a mantissa.
        product=(g*s[:,:,None])*w[:,None,None]
    else:
        product=g*(s*w[:,None])[:,:,None]
    z=tl.sum(tl.reshape(product,(8,256)),axis=0)
    tl.store(Z+token*2048+col,_bf(z*Factor,True))


def down(d,maps,name,record=None):
    x,s=d["mid"],d["scale"]
    if name=="px27":
        return variant.restore(x,s,d["dw"],d["dws"],maps,name,record),None
    w=int(name[1:])
    c=torch.empty((65536,2048),device=x.device,dtype=torch.int8)
    e=torch.empty((65536,2048//w),device=x.device,dtype=torch.uint8)
    h=_zip[(ops.TILES*16,)](x,d["dw"],s,d["dws"],maps[2],c,e,w,name.startswith("e"),
        num_warps=8,num_stages=2,enable_fp_fusion=False,sched_latency="mmac5-ds6")
    if record is not None: record["down"]=h
    return c,e


def merge(d,name,code,step,record=None):
    if step is None: return ops.merge(code,d["weights"],d["inverse"],d["factor"],record)
    z=torch.empty_like(d["out"])
    h=_sum8[(65536,)](code,step,d["weights"],d["inverse"],z,d["factor"],int(name[1:]),
                      name.startswith("e"),num_warps=1,num_stages=1,enable_fp_fusion=False)
    if record is not None: record["mix"]=h
    return z


def check(name,d,c,s,z):
    if name=="px27":
        assert torch.equal(c.view(torch.int16),d["down"].view(torch.int16))
        assert torch.equal(z.view(torch.int16),d["out"].view(torch.int16))
        return dict(exact=True,MiB=256)
    width=int(name[1:])
    style="e6m2" if name.startswith("e") else "power"
    src=d["down"].float().view(-1,width)
    peak=src.abs().amax(1,keepdim=True)
    ref=step8(peak,style)
    q=(src/ref).round().clamp_(-127,127)
    raw=s.int().view(-1,1)
    observed=(((raw+380)<<21) if style=="e6m2" else (raw<<23)).view(torch.float32)
    decoded=(c.view_as(src).float()*observed).view_as(d["down"])
    err=moe_replay.l2(decoded,d["down"])
    target=(q*ref).view_as(d["down"])
    v=target[d["inverse"].long()].view(8192,8,2048)
    result=mix(v,d["weights"].view(8192,8,1),d["factor"],2)
    same=moe_replay.l2(z,result)
    detail=dict(MiB=(c.numel()+s.numel())/2**20,
        code_diff=int((c.view_as(q)!=q).sum()),scale_diff=int((ref!=observed).sum()),
        same_down=moe_replay.l2(decoded,target),same_merge=same,
        alg_down=err,alg_merge=moe_replay.l2(z,d["out"]))
    assert max(same,detail["same_down"])<.01 and detail["scale_diff"]==0,detail
    return detail


def study(paths,r,args,load):
    assert "px27" in r["arms"]
    r.update(diagnostic=True,meaning="post-Down algorithm change. Staged codes to mixed BF16 result.")
    for path in paths:
        d=load(path)
        maps=variant.mapped(ops.maps(d["counts"]),"px27")
        row=dict(site=d["call"],checks={})
        pairs={}
        for key in ("px27","p4","p8","e8","e16"):
            rec={}
            a,b=down(d,maps,key,rec)
            z=merge(d,key,a,b,rec)
            row["checks"][key]=check(key,d,a,b,z)
            print("verify",d["call"],key,row["checks"][key],flush=True)
            pairs[key]=(a,b,z)
            ids={op:binary_id(h) for op,h in rec.items()}
            assert r["binaries"].setdefault(key,ids)==ids
            for op,h in rec.items():
                sha=ids[op]["sha256"]
                if sha not in r["isa"]: r["isa"][sha]=inspect(h)
                if op=="down": assert r["isa"][sha]["static"].get("v_mmac_i32_16x16x32_i8",0)
        for stage in ("down","mix","chain"):
            def call(k):
                if stage=="down":
                    v,w=down(d,maps,k)
                    return v if w is None else (v,w)
                if stage=="mix":
                    return merge(d,k,*pairs[k][:2])
                return merge(d,k,*down(d,maps,k))
            row[stage],outputs=paired({k:lambda name=k:call(name) for k in pairs},
                                       rounds=r["rounds"],burst=args.burst)
            for k,obs in outputs.items():
                if isinstance(obs,tuple):
                    assert all(torch.equal(a,b) for a,b in zip(obs,pairs[k][:2],strict=True))
                else: assert torch.equal(obs,pairs[k][0 if stage=="down" else 2])
            print(d["call"],stage,row[stage]["median_us"],flush=True)
            del outputs
        r["tests"].append(row)
        del pairs,d
    r["verified"]=True
    Path("ffn-zip.json").write_text(json.dumps(r,allow_nan=False)+"\n")
