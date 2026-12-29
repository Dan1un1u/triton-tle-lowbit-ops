"""M20. Co-design the route descriptor and the two consumers, preserving K, N and scale."""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from bench_five import paired
from qwen3_int8.int8_gemm import _scaled_gemm_tile
from ffn_isa import inspect
from moe_next import binary_id
import ffn_ops as ops


# 16 bits for the base row, 7 bits for the expert, 8 bits for the number
# of valid rows. Zero is a padding task. A non-empty offset fits even
# when the last of the 65536 rows is the only one assigned to an expert.
@triton.jit
def _describe(Ends,First,Owner,Packets):
    pos=tl.program_id(0)*256+tl.arange(0,256)
    e=tl.load(Owner+pos,pos<639,128)
    k=tl.minimum(e,127)
    start=tl.load(Ends+k-1,k>0,0)
    stop=tl.load(Ends+k)
    idx=tl.load(First+k-1,k>0,0)
    base=start+128*(pos-idx)
    n=tl.minimum(stop-base,128)
    tl.store(Packets+pos,tl.where(e<128,base+(e<<16)+(n<<23),0),pos<639)
    # One slot per expert. At most one tail exists, no sort or atomics.
    m=tl.minimum(pos,127)
    end=tl.load(Ends+m)
    cnt=(end-tl.load(Ends+m-1,m>0,0))&127
    word=tl.where((cnt>0)&(cnt<=64),end-cnt+(m<<16)+(cnt<<23),0)
    tl.store(Packets+639+pos,word,pos<128)


def describe(meta,k=None):
    word=torch.empty((767,),device=meta[0].device,dtype=torch.int32)
    handle=_describe[(3,)](*meta,word,num_warps=4)
    if k is not None: k["describe"]=handle
    return word


@triton.jit
def _product(X,W,XS,WS,Order,Packets,Y,GATE:tl.constexpr,
             M:tl.constexpr,LOW:tl.constexpr,UNMASKED:tl.constexpr):
    C:tl.constexpr=12 if GATE else 16
    tile=tl.program_id(0)//C
    j=tl.program_id(0)%C
    info=tl.load(Packets+tile)
    n=info>>23
    if n>LOW and n<=M:
        base=info&65535
        e=(info>>16)&127
        i=tl.arange(0,M)
        r=base+i
        if GATE:
            src=tl.load(Order+r,i<n,0).to(tl.int32)//8
            k=tl.arange(0,64)
            b=tl.arange(0,128)
            c=j//2*256+j%2*64+b//64*128+b%64
            px=X+src[:,None]*2048+k[None,:]
            pw=W+e*(1536*2048)+((c//16)*(16*2048)+c%16*64)[None,:]+k[:,None]
            a=tl.zeros((M,128),tl.int32)
            for u in range(0,2048,64):
                a=tl.dot(tl.load(px+u),tl.load(pw+u*16),a,out_dtype=tl.int32)
            sx=tl.load(XS+src)
            sw=tl.load(WS+e*1536+c)
            pair=(a.to(tl.float32)*sx[:,None]*sw[None,:]).to(tl.bfloat16).to(tl.float32)
            g,h=tl.split(tl.trans(tl.reshape(pair,(M,2,64)),(0,2,1)))
            z=g*h*(1.0/(1.0+tl.exp(-g)))
            tl.store(Y+r[:,None]*768+j*64+tl.arange(0,64)[None,:],z,i[:,None]<n)
        elif UNMASKED:
            # Invalid tail rows reuse a legal row *of the same expert*.
            # Their dot products are discarded. Distinguish removing a
            # predicate from changing the tile or padded work.
            source=tl.where(i<n,r,base)
            col=j*128+tl.arange(0,128)
            l=tl.arange(0,128)
            ax=X+source[:,None]*768+l[None,:]
            bw=W+e*(2048*768)+l[:,None]+col[None,:]*768
            a=tl.zeros((M,128),tl.int32)
            for u in range(0,768,128):
                a=tl.dot(tl.load(ax+u),tl.load(bw+u),a,out_dtype=tl.int32)
            sx=tl.load(XS+source)
            sw=tl.load(WS+e*2048+col)
            z=a.to(tl.float32)*sx[:,None]*sw[None,:]
            tl.store(Y+r[:,None]*2048+col[None,:],z,i[:,None]<n)
        else:
            _scaled_gemm_tile(X+base*768,W+e*(2048*768),XS+base,WS+e*2048,Y+base*2048,
                              j,n,2048,768,768,1,768,1,2048,1,M,128,128)


def product(d,c,s,pack,gate,mode,h=None):
    if gate:
        a=[d[k] for k in ("x","w","xs","ws")]
    else:
        a=[c,d["dw"],s,d["dws"]]
    out=torch.empty((65536,768 if gate else 2048),device=pack.device,dtype=torch.bfloat16)
    key="gate" if gate else "down"
    unmasked="u" in mode and not gate
    split=int(mode.rstrip("u"))
    passes={128: [(128,0)],64:[(128,64),(64,0)],32:[(128,64),(64,32),(32,0)]}
    for m,lo in passes[split]:
        words=pack[:639] if m==128 else pack[639:]
        grid=(words.numel()*(12 if gate else 16),)
        k=_product[grid](*a,d["order"],words,out,gate,m,lo,unmasked,
                         num_warps=max(2,(4 if gate else 8)*m//128),
                         num_stages=2,enable_fp_fusion=False)
        if h is not None: h[key+str(m)]=k
    return out


def trial(paths,report,args,load,oracle,check):
    report.update(phase="packets",diagnostic=True)
    for path in paths:
        d=load(path)
        stamps={}
        detail=dict(site=d["call"],checks={},isa={})
        meta=ops.maps(d["counts"])
        pack=describe(meta,stamps)
        words=pack.cpu().tolist()
        start=0
        want=[]
        tails=[]
        for e,n in enumerate(d["counts"].cpu().tolist()):
            for i in range(0,n,128):
                want.append(start+i+(e<<16)+(min(n-i,128)<<23))
            tails.append(want[-1] if 0<n%128<=64 else 0)
            start+=n
        assert words==want+[0]*(639-len(want))+tails
        detail["tile_count"]={m:sum(1 for w in want if m//2<w>>23<=m) for m in [32,64,128]}
        detail["tile_count"][32]=sum(1 for w in want if 0<w>>23<=32)
        def measure(label,fn,expect):
            for key,func in fn.items():
                result=func()
                if not torch.equal(result,expect): raise ValueError((label,key))
                del result
            t,vals=paired(fn,rounds=report["rounds"],burst=args.burst)
            assert all(torch.equal(v,expect) for v in vals.values())
            print("packet",d["call"],label,t["median_us"],flush=True)
            detail[label]=t
        for gate,label in ((True,"gate"),(False,"down")):
            modes=("128","64","32") if gate else ("128","64","32","128u","64u","32u")
            def once(k,record=None): return product(d,d["mid"],d["scale"],pack,gate,k,record)
            def base():
                if gate: return ops.gate(d,meta,stamps)
                return ops.down(d["mid"],d["scale"],d["dw"],d["dws"],meta,stamps)
            expect=base()
            assert binary_id(stamps[label])==report["reference"][label]
            for u in modes:
                log={}
                assert torch.equal(once(u,log),expect)
                stamps.update({n+":"+u:v for n,v in log.items()})
            measure(label,dict(s296=base,**{k:lambda a=k:once(a) for k in modes}),expect)
            del expect
        for name,k in stamps.items():
            code=binary_id(k)
            v=code["sha256"]
            detail["isa"][name]=v
            if v not in report["isa"]: report["isa"][v]=inspect(k)
        def chain(g,w):
            inv=ops.invert(d["order"])
            mp=ops.maps(d["counts"])
            table=describe(mp)
            x=product(d,None,None,table,True,g)
            c,s=ops.encode(x)
            y=product(d,c,s,table,False,w)
            return c,s,y,ops.merge(y,d["weights"],inv,d["factor"])
        ref=oracle(d)
        methods={"s296":lambda:ops.control(d)}
        for g,w in (("128","128"),("128","128u"),("64","64u"),("32","32u")):
            methods[g+"/"+w]=lambda a=g,b=w:chain(a,b)
        for name,fn in methods.items():
            r=detail["checks"][name]=check(d,ref,fn())
            assert r["ok"] and r["exact"],r
        del ref
        measure("experts",{k:lambda f=v:f()[-1] for k,v in methods.items()},d["out"])
        report["tests"].append(detail)
        Path("ffn-packets.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    report["verified"]=True
    Path("ffn-packets.json").write_text(json.dumps(report,allow_nan=False)+"\n")
