"""M80. All six p16n pairs stay inside a workgroup until the row scale is ready."""
import torch
import triton
import triton.language as tl
from ffn_round import _bf, _inv


@triton.jit
def _project(x,W,S,U,expert,sx,j,M:tl.constexpr):
    c=j*256+tl.arange(0,256)
    k=tl.arange(0,64)
    w=W+expert*1536*2048+((c//16)*32768+(c%16)*64)[None,:]+k[:,None]
    z=tl.zeros((M,256),tl.int32)
    for p in range(0,2048,64):
        z=tl.dot(tl.load(x+p),tl.load(w+p*16),z,out_dtype=tl.int32)
    sw=tl.load(U+expert*1536+c)
    v=_bf(z.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
    gate,up=tl.split(tl.trans(tl.reshape(v,(M,2,128)),(0,2,1)))
    return _bf(gate*up*_inv(gate,S,8),True)


@triton.jit
def _insert(y,safe,inv):
    a=y.to(tl.float32)
    q=a*inv[:,None]
    q=tl.fma(tl.fma(-q,safe[:,None],a),inv[:,None],q)
    q=tl.maximum(-127.0,tl.minimum(127.0,q))
    return ((q+12582912.0).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)


@triton.jit
def _full_row(X,W,S,U,O,T,C,L,M:tl.constexpr,PACK:tl.constexpr,LOCAL:tl.constexpr):
    pid=tl.program_id(0)
    desc=tl.load(T+pid//(128//M))
    first=(pid%(128//M))*M
    if (desc>>23)>first:
        expert=(desc>>16)&127
        rows=first+tl.arange(0,M)
        live=rows<(desc>>23)
        row=(desc&65535)+rows
        ix=tl.load(O+row,live,0).to(tl.int32)//8
        x=X+ix[:,None]*2048+tl.arange(0,64)[None,:]
        sx=tl.load(S+ix)
        buf=()
        if LOCAL:
            peak=tl.zeros((M,),tl.float32)
        else:
            peak=tl.full((M,128),0,tl.uint16)
        for j in tl.static_range(0,6):
            y=_project(x,W,S,U,expert,sx,j,M)
            if PACK:
                # Tie the two BF16s to the same VGPR before the next dot.
                y=tl.inline_asm_elementwise("",constraints="=v,0",args=[y],
                    dtype=tl.bfloat16,is_pure=False,pack=2)
            buf=buf+(y,)
            if LOCAL:
                peak=tl.maximum(peak,tl.max(tl.abs(y.to(tl.float32)),axis=1))
            else:
                a=y.to(tl.uint16,bitcast=True)&0x7fff
                peak=tl.maximum(a,peak).to(tl.uint16)
        if LOCAL:
            scale=peak*(1./127.)
        else:
            scale=tl.max(peak.to(tl.bfloat16,bitcast=True).to(tl.float32),axis=1)*(1./127.)
        tl.store(L+row,scale,live)
        safe=tl.where(scale>0.,scale,1.)
        inv=1./safe
        for j in tl.static_range(0,6):
            codes=_insert(buf[j],safe,inv)
            tl.store(C+row[:,None]*768+j*128+tl.arange(0,128)[None,:],codes,live[:,None])


CASES={"m64":(64,8,True,False),
       "m64_reduce":(64,8,True,True),
       "m128":(128,16,True,False),
       "m128_reduce":(128,16,True,True)}


def direct(d,meta,case,stamp=None,poison=False):
    if case=="tier61":
        from ffn_candidate import project
        from ffn_ops import encode
        return encode(project(d,meta,case))
    m,w,pack,early=CASES[case]
    c=torch.empty_like(d["mid"])
    s=torch.empty_like(d["scale"])
    if poison:
        c.fill_(-128)
        s.fill_(float("nan"))
    obj=_full_row[(639*(128//m),)](d["x"],d["w"],d["xs"],d["ws"],d["order"],meta[2],
                       c,s,m,pack,early,num_warps=w,num_stages=2,enable_fp_fusion=False)
    if stamp is not None: stamp.append(obj)
    return c,s


def study(*args):
    crossover(*args,CASES,direct,"one-scale")


def crossover(paths,r,args,load,oracle,check,cases,produce,label):
    from pathlib import Path
    import json
    from ffn_native import bucket
    import ffn_ops as ops
    import ffn_candidate as variants
    from ffn_isa import inspect
    from moe_next import binary_id
    from bench_five import paired

    assert "tier61" in r["arms"]
    r.update(control="tier61",diagnostic=True,layouts=cases)
    path=Path("ffn-"+label+".json")
    def save(): path.write_text(json.dumps(r,allow_nan=False)+"\n")
    for fn in paths:
        d=load(fn)
        truth=oracle(d)
        meta=variants.mapped(ops.maps(d["counts"]),"tier61")
        sample=dict(site=d["call"],checks={},errors={})
        def ready(key):
            return produce(d,meta,key)

        def complete(key):
            order,_,inv,*maps=bucket(d["ids"],2)
            c,s=produce(dict(d,order=order),maps,key)
            y=variants.restore(c,s,d["dw"],d["dws"],maps,"tier61")
            return c,s,y,ops.merge(y,d["weights"],inv,d["factor"])

        for key in ["tier61",*cases]:
            ptr=[]
            c,s=produce(d,meta,key,ptr,True)
            assert (c!=-128).all() and torch.isfinite(s).all(),("coverage",key)
            bad_c=int((c!=d["mid"]).sum())
            bad_s=int((s.view(torch.int32)!=d["scale"].view(torch.int32)).sum())
            sample["errors"][key]=[bad_c,bad_s]
            for i,h in enumerate(ptr):
                stamp=binary_id(h)
                tag=key+(f"_{i}" if len(ptr)>1 else "")
                assert r["binaries"].setdefault(tag,stamp)==stamp
                digest=stamp["sha256"]
                if digest not in r["isa"]: r["isa"][digest]=inspect(h)
            report=check(d,truth,complete(key))
            sample["checks"][key]=report
            print(label,d["call"],key,bad_c,bad_s,report["output_l2"],flush=True)
            del c,s

        allowed=[k for k,x in sample["checks"].items() if x["exact"] and x["ok"] and
                 not any(sample["errors"][k])]
        assert "tier61" in allowed
        for name,fnc in (("gate_encode",ready),("from_topk",complete)):
            vals,results=paired({k:lambda case=k:fnc(case) for k in allowed},
                                rounds=r["rounds"],burst=args.burst)
            for k,got in results.items():
                assert torch.equal(got[0],d["mid"])
                assert torch.equal(got[1].view(torch.int32),d["scale"].view(torch.int32))
                if name=="from_topk": assert check(d,truth,got)==sample["checks"][k]
            sample[name]=vals
            print(label,d["call"],name,vals["median_us"],flush=True)
            del results,got
        r["tests"].append(sample)
        save()
        del d,truth
    assert [x["site"] for x in r["tests"]]==[0,60,120,191]
    r["verified"]=True
    save()
