"""M83. Isolating the cost of the Down result format from an extra reduction.
Diagnostic only. None of these formats changes the projection's INT8 MMAC.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench_five import paired
from moe_replay import l2,integer_mm
from moe_next import binary_id
from ffn_isa import inspect
from ffn_round import _bf
from ffn_candidate import mapped,restore
from ffn_place import finish
from mix_norm import _parity_sum
import ffn_ops as ops


@triton.jit
def _coded_tile(X,W,S,U,Y,L,t,j,M:tl.constexpr,Q:tl.constexpr):
    off=t&65535
    e=(t>>16)&127
    i=tl.arange(0,M)
    r=off+i
    valid=i<(t>>23)
    row=tl.where(valid,r,off)
    b=tl.arange(0,128)
    col=j*128+b
    ax=X+row[:,None]*768+b[None,:]
    bw=W+e*2048*768+col[None,:]*768+b[:,None]
    z=tl.zeros((M,128),tl.int32)
    for u in range(0,768,128):
        z=tl.dot(tl.load(ax+u),tl.load(bw+u),z,out_dtype=tl.int32)
    sx=tl.load(S+row)
    sw=tl.load(U+2048*e+col)
    prod=z.to(tl.float32)*sx[:,None]
    if Q==1:
        # M83b. Force the FP32 boundary in the contract. On gfx936 a
        # multiply followed by truncation can become v_fma_mix*_f16
        # even with enable_fp_fusion=False. See the untimed Q==4 probe.
        v=tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2",constraints="=v,v,v",
                     dtype=tl.float32,is_pure=True,pack=1,args=[prod,sw[None,:]])
    else:
        v=prod*sw[None,:]
    dst=r[:,None]*2048+col[None,:]
    if Q==0:
        tl.store(Y+dst,_bf(v,True),valid[:,None])
    elif Q==1 or Q==4:
        tl.store(Y+dst,v.to(tl.float16),valid[:,None])
    else:
        # Finite E5M6 on a binary16 grid. Saturate before conversion. Keep
        # the sign including negative zero, subnormals and ties to even.
        a=tl.minimum(65024.,tl.maximum(-65024.,v)).to(tl.float16)
        u=a.to(tl.uint16,bitcast=True).to(tl.uint32)
        q=((u+7+((u>>4)&1))>>4).to(tl.uint16)
        if Q==2:
            # Keep the reduced values but retain the full 16-bit write.
            tl.store(Y+dst,(q<<4).to(tl.uint16).to(tl.float16,bitcast=True),valid[:,None])
        else:
            tl.store(Y+dst,(q>>4).to(tl.uint8),valid[:,None])
            even,odd=tl.split(tl.reshape(q,(M,64,2)))
            pack=((even&15)|((odd&15)<<4)).to(tl.uint8)
            tl.store(L+r[:,None]*1024+j*64+tl.arange(0,64)[None,:],pack,valid[:,None])


@triton.jit
def _coded(X,W,S,U,Word,Y,L,Q:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Word+pid//16)
    if (t>>23)>64:
        _coded_tile(X,W,S,U,Y,L,t,pid%16,128,Q)
    elif (t>>23)>32:
        _coded_tile(X,W,S,U,Y,L,t,pid%16,64,Q)
    elif t>0:
        _coded_tile(X,W,S,U,Y,L,t,pid%16,32,Q)


@triton.jit
def _mix_bits(Y,L,W,Order,Skip,G,Out,X,S,Factor:tl.constexpr,Q:tl.constexpr,NORM:tl.constexpr):
    pid=tl.program_id(0)
    width:tl.constexpr=2048 if NORM else 256
    token=pid//(2048//width)
    c=pid%(2048//width)*width+tl.arange(0,width)
    i=token*8+tl.arange(0,8)
    row=tl.load(Order+i)
    p=tl.load(W+i)
    z=tl.load(Y+row[:,None]*2048+c[None,:])
    if Q==3 or Q==5:
        if Q==3:
            k=pid%(2048//width)*(width//2)+tl.arange(0,width//2)
            pair=tl.load(L+row[:,None]*1024+k[None,:])
            lo=tl.reshape(tl.join(pair&15,pair>>4),(8,width))
        else:
            pair=tl.load(L+row[:,None]*1024+(c//2)[None,:]).to(tl.int32)
            lo=(pair>>((c&1)[None,:]*4))&15
        bits=((z.to(tl.uint16)<<8)|(lo.to(tl.uint16)<<4)).to(tl.uint16)
        v=bits.to(tl.float16,bitcast=True).to(tl.float32)
    else:
        v=z.to(tl.float32)
    off=token*2048+c
    if NORM:
        mix=_parity_sum(v*p[:,None],2048)
        h=(mix*Factor).to(tl.bfloat16).to(tl.float32)
        total=h+tl.load(Skip+off).to(tl.float32)
        tl.store(Out+off,total.to(tl.bfloat16))
        inv=tl.rsqrt(tl.sum(total*total,axis=0)*(1./2048.)+1.e-6)
        unit=(total*inv).to(tl.bfloat16).to(tl.float32)
        a=(unit*tl.load(G+c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        peak=tl.max(tl.abs(a),axis=0)
        b=a*(127./tl.where(peak>0.,peak,1.))
        r=tl.maximum(-127.,tl.minimum(127.,b))
        code=((r+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
        even,odd=tl.split(tl.reshape(code.to(tl.uint8,bitcast=True),(1024,2)))
        word=tl.arange(0,1024)
        plane=(token//256)*32+word//32
        dst=(plane*256+token%256)*32+word%32
        tl.store(X.to(tl.pointer_type(tl.uint16))+dst,even.to(tl.uint16)|(odd.to(tl.uint16)<<8),cache_modifier=".cs")
        tl.store(S+token,peak*(1./127.))
    else:
        tl.store(Out+off,tl.sum(v*p[:,None],axis=0)*Factor)


def producer(d,meta,mode,st=None):
    if mode==-1:
        return restore(d["mid"],d["scale"],d["dw"],d["dws"],meta,"tier61",st),None
    if mode==5:
        mode=3
    y=torch.empty_like(d["down"],dtype=(torch.bfloat16,torch.float16,torch.float16,torch.uint8,torch.float16)[mode])
    lo=y.new_empty((65536,1024)) if mode==3 else None
    h=_coded[(639*16,)](d["mid"],d["dw"],d["scale"],d["dws"],meta[2],y,lo,mode,
                         num_warps=8,num_stages=2,enable_fp_fusion=False,sched_latency="mmac5-ds10")
    if st is not None: st["down"]=h
    return y,lo


def consume(d,buf,mode,norm,st=None):
    y,l=buf
    if mode==-1: return finish(y,"tier61",d,norm,st)
    h=torch.empty_like(d["out"])
    x=torch.empty_like(h,dtype=torch.int8) if norm else None
    s=y.new_empty((8192,),dtype=torch.float32) if norm else None
    obj=_mix_bits[(8192 if norm else 65536,)](y,l,d["weights"],d["inverse"],
                            d["skip"] if norm else None,d["next_gamma"] if norm else None,
                            h,x,s,d["factor"],mode,norm,num_warps=4 if norm else 1,
                            num_stages=1,enable_fp_fusion=False)
    if st is not None: st["next" if norm else "mix"]=obj
    return (h,x,s) if norm else (h,)


def reference(d):
    raw=torch.empty_like(d["down"],dtype=torch.float32)
    start=0
    for e,n in enumerate(d["counts"].tolist()):
        if not n: continue
        sl=slice(start,start+n)
        raw[sl]=integer_mm(d["mid"][sl],d["dw"][e])*d["scale"].reshape(-1)[sl,None]*d["dws"][e].view(1,-1)
        start+=n
    assert start==65536 and torch.equal(raw.bfloat16(),d["down"])
    halves=raw.half()
    assert torch.isfinite(halves).all()
    u=raw.clamp(-65024.,65024.).half().view(torch.int16).int()&65535
    small=(((u+7+((u>>4)&1))>>4)<<4).short().view(torch.float16)
    return {0:d["down"],1:halves,2:small,3:small},int((raw.abs()>65024.).sum())


def view(buf):
    y,l=buf
    if l is None: return y
    low=torch.stack([l&15,l>>4],dim=-1).reshape(y.shape)
    return ((y.short()<<8)|(low.short()<<4)).view(torch.float16)


def mixture(d,h):
    vals=h[d["inverse"].long()].float().view(8192,8,2048)*d["weights"].view(8192,8,1)
    return (vals.sum(1)*d["factor"]).bfloat16()


def bit_changes(x,y):
    assert x.dtype==y.dtype and x.shape==y.shape
    as_int={1:torch.int8,2:torch.int16,4:torch.int32}[x.element_size()]
    return int((x.view(as_int)!=y.view(as_int)).sum())


def study(paths,r,args,load):
    r.update(diagnostic=True,algorithm_change=True,control="tier61")
    modes=dict(tier61=-1,bf=0,half=1,e5m6=2,pack12=3,lanes=5)
    def save(): Path("ffn-bits.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        norm="next_gamma" in d
        meta=mapped(ops.maps(d["counts"]),"tier61")
        ref,nclip=reference(d)
        base=consume(d,(d["down"],None),-1,norm)
        row=dict(site=d["call"],checks={},alloc_bytes={},wire_controls={})
        # Count all changed half-words, distinguish signed zero, inspect
        # only the mismatches at higher precision. Not an eligible path.
        mixed_prec=producer(d,meta,4)[0]
        neq=mixed_prec.view(torch.int16)!=ref[1].view(torch.int16)
        rr,cc=neq.nonzero(as_tuple=True)
        ex=torch.repeat_interleave(torch.arange(128,device="cuda"),d["counts"].long(),output_size=65536)
        n=rr.numel()
        fits=0
        for ix in range(0,n,8192):
            i,j=rr[ix:ix+8192],cc[ix:ix+8192]
            e=ex[i]
            total=(d["mid"][i].int()*d["dw"][e,j].int()).sum(1).float()
            # Round the exact product of two FP32 operands directly to
            # binary16 using the CPU (NumPy casts double to half directly).
            import numpy as np
            left=(total*d["scale"].reshape(-1)[i]).double().cpu().numpy()
            right=d["dws"].view(128,-1)[e,j].double().cpu().numpy()
            exact=(left*right).astype(np.float16).view(np.int16)
            fits+=int((exact==mixed_prec[i,j].view(torch.int16).cpu().numpy()).sum())
        row["unforced_half"]={"diff":n,"value_diff":int((mixed_prec!=ref[1]).sum()),
                              "direct_fit":fits,"elements":mixed_prec.numel()}
        print("M83 unforced",row["unforced_half"],flush=True)
        del ex,mixed_prec,neq,rr,cc
        buffers={}
        expected={}
        for name,m in modes.items():
            ptr={}
            prod=buffers[name]=producer(d,meta,m,ptr)
            h=view(prod)
            want=ref[min(3,max(0,m))]
            if not torch.equal(h.view(torch.int16),want.view(torch.int16)):
                raise AssertionError((name,int((h.view(torch.int16)!=want.view(torch.int16)).sum()),
                                      int((h!=want).sum()),float((h.float()-want.float()).abs().max())))
            mixed=consume(d,prod,m,False,ptr)[0]
            nxt=expected[name]=consume(d,prod,m,norm,ptr)
            if m in (0,3,5):
                same=expected["e5m6" if m else "tier61"]
                delta=[bit_changes(x,y) for x,y in zip(nxt,same,strict=True)]
                if m==0:
                    assert not any(delta),delta
                else:
                    # The decoded FP16 projection was checked bitwise above.
                    # Changed lane orders can alter either reduction. Reject
                    # such arms as layout-only evidence; log both boundaries.
                    bare=consume(d,buffers["e5m6"],2,False)[0]
                    delta.insert(0,bit_changes(bare,mixed))
                    row["wire_controls"][name]=dict(delta=delta,matched=not any(delta),
                        relative=[l2(a,b) for a,b in zip(nxt,same,strict=True)])
                    print("wire",name,delta,flush=True)
            test=dict(contract=l2(mixed,mixture(d,want)),down=l2(h,d["down"]),clipped=nclip if m>=2 else 0,
                      output=l2(mixed,d["out"]),after_add=l2(nxt[0],base[0]))
            if norm:
                def scaled(v):
                    return v[1].view(32,32,256,64).transpose(1,2).reshape(8192,2048).float()*v[2][:,None]
                test["qkv_input"]=l2(scaled(nxt),scaled(base))
            row["alloc_bytes"][name]=sum(x.numel()*x.element_size() for x in prod if x is not None)
            assert test["contract"]<.01
            row["checks"][name]=test
            for k,h in ptr.items():
                dig=binary_id(h)
                assert r["binaries"].setdefault(name+"_"+k,dig)==dig
                if dig["sha256"] not in r["isa"]: r["isa"][dig["sha256"]]=inspect(h)
            print("M83",d["call"],name,test,flush=True)
        for metric,fn in (("down",lambda k:producer(d,meta,modes[k])),
                          ("consume",lambda k:consume(d,buffers[k],modes[k],norm)),
                          ("down_to_next",lambda k:consume(d,producer(d,meta,modes[k]),modes[k],norm))):
            def execute(k):
                return tuple(x for x in fn(k) if x is not None)
            t,result=paired({k:lambda key=k:execute(key) for k in modes},rounds=r["rounds"],burst=args.burst)
            for k,val in result.items():
                correct=tuple(x for x in buffers[k] if x is not None) if metric=="down" else expected[k]
                assert all(torch.equal(x,y) for x,y in zip(val,correct,strict=True))
            row[metric]=t
            print("M83",metric,t["median_us"],flush=True)
            del result
        r["tests"].append(row)
        save()
        del buffers,expected,ref,d
    r["wire_match"]={name:all(x["wire_controls"][name]["matched"] for x in r["tests"])
                     for name in ("pack12","lanes")}
    r["verified"]=True
    save()
