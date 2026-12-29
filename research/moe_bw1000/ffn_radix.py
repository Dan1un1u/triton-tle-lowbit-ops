"""M104, sensitivity to a group multiplier *inside* the INT32 accumulator.

Not a new production quantizer. Time a real S296 routed workload with runtime
unit factors, provided at no cost. Separately check nontrivial scale ratios.
The producer has to pay for computing/storing these, see M94.
"""
import torch
import triton
import triton.language as tl
from ffn_round import _bf
from ffn_compare import probes
from ffn_candidate import mapped
from moe_replay import integer_mm
import ffn_ops as ops


@triton.jit
def _radix(X,W,S,U,A,Y,t,j,M:tl.constexpr,G:tl.constexpr,MODE:tl.constexpr):
    e=(t>>16)&127
    i=tl.arange(0,M)
    start=t&65535
    r=i+start
    valid=i<(t>>23)
    row=tl.where(valid,r,start)
    k=tl.arange(0,128)
    c=j*128+k
    px=X+row[:,None]*768+k[None,:]
    pw=W+e*2048*768+c[None,:]*768+k[:,None]
    z=tl.zeros((M,128),tl.int32)
    if G==1:
        for h in range(0,768,128):
            z=tl.dot(tl.load(px+h),tl.load(pw+h),z,out_dtype=tl.int32)
    else:
        for g in range(0,G):
            if MODE:
                a=tl.load(A+g*65536+row).to(tl.int32)[:,None]
            w=tl.zeros((M,128),tl.int32)
            for h in range(0,6//G):
                offset=g*(768//G)+h*128
                w=tl.dot(tl.load(px+offset),tl.load(pw+offset),w,out_dtype=tl.int32)
            if MODE==0:
                z+=w
            elif MODE==1:
                z+=w<<a
            elif MODE==2:
                z+=w*a
            elif MODE==3:
                # A group covers at most 384 signed INT8 products.
                # 384*128*128 < 2^23, so the signed 24-bit input is exact.
                z=tl.inline_asm_elementwise("v_mad_i32_i24 $0, $1, $2, $3",constraints="=v,v,v,v",
                                     dtype=tl.int32,is_pure=True,pack=1,args=[w,a,z])
            else:
                z=tl.inline_asm_elementwise("v_lshl_add_u32 $0, $1, $2, $3",constraints="=v,v,v,v",
                                     dtype=tl.int32,is_pure=True,pack=1,args=[w,a,z])
    scale=tl.load(S+row)
    sw=tl.load(U+e*2048+c)
    y=_bf(z.to(tl.float32)*scale[:,None]*sw[None,:],True)
    tl.store(Y+r[:,None]*2048+c[None,:],y,valid[:,None])


@triton.jit
def _project(X,W,S,U,A,Packet,Y,G:tl.constexpr,MODE:tl.constexpr):
    i=tl.program_id(0)
    t=tl.load(Packet+i//16)
    n=t>>23
    if n>64:
        _radix(X,W,S,U,A,Y,t,i%16,128,G,MODE)
    elif n>32:
        _radix(X,W,S,U,A,Y,t,i%16,64,G,MODE)
    elif n>0:
        _radix(X,W,S,U,A,Y,t,i%16,32,G,MODE)


def down(d,meta,c,s,ptr,key):
    g,mode=CASES[key]
    coeff=d["shift" if mode in (1,4) else "gain"]
    y=c.new_empty((65536,2048),dtype=torch.bfloat16)
    h=_project[(639*16,)](c,d["dw"],s,d["dws"],coeff,meta[2],y,g,mode,
                        num_warps=8,num_stages=2,enable_fp_fusion=False,sched_latency="mmac5-ds10")
    if ptr is not None: ptr["down"]=h
    return y


CASES={"baseline":(1,0),"add6":(6,0),"shift6":(6,1),"mul6":(6,2),
       **{name+str(g):(g,m) for g in (2,3,6) for name,m in (("mad",3),("shadd",4))}}


def verify(d,meta):
    # Check the whole first real routing snapshot with synthetic, non-unit
    # multipliers applied to its exact projection inputs. No model score.
    result={}
    idx=torch.arange(65536,device="cuda",dtype=torch.int32)
    for g in (2,3,6):
        shift=torch.stack([((idx+3*k)&7).byte() for k in range(g)])
        gain=torch.stack([((17*idx+11*k)&127).byte()+1 for k in range(g)])
        varied=dict(d,gain=gain,shift=shift)
        truth=[torch.empty_like(d["down"]) for _ in range(2)]
        offset=0
        for e,n in enumerate(d["counts"].tolist()):
            if not n: continue
            rows=slice(offset,offset+n)
            acc=[torch.zeros((n,2048),dtype=torch.int32,device="cuda") for _ in range(2)]
            for k in range(g):
                cols=slice(k*(768//g),(k+1)*(768//g))
                a=integer_mm(d["mid"][rows,cols],d["dw"][e,:,cols]).int()
                acc[0]+=a*gain[k,rows,None].int()
                acc[1]+=a<<shift[k,rows,None].int()
            for v,w in zip(truth,acc,strict=True):
                v[rows]=(w.float()*d["scale"].view(-1)[rows,None]*
                         d["dws"][e].view(1,-1)).bfloat16()
            offset+=n
        assert offset==65536
        for name,(groups,mode) in CASES.items():
            if groups!=g or not mode: continue
            got=down(varied,meta,d["mid"],d["scale"],None,name)
            ref=truth[mode in (1,4)]
            assert torch.isfinite(got).all()
            assert torch.equal(got.view(torch.int16),ref.view(torch.int16)),name
            result[name]=got.numel()
        del truth
    return result


def study(paths,r,args,load,oracle,check):
    def fetch(path):
        d=load(path)
        if "nonunit_exact" not in r:
            r["nonunit_exact"]=verify(d,mapped(ops.maps(d["counts"]),"tier61"))
        d["shift"]=torch.zeros((6,65536),device="cuda",dtype=torch.uint8)
        d["gain"]=torch.ones_like(d["shift"])
        return d
    r.update(ineligible=True,methods=CASES,omitted="runtime factors ready, time identity factors only")
    changes={name:lambda d,m,c,s,ptr,k=name:down(d,m,c,s,ptr,k) for name in CASES}
    probes(paths,r,args,fetch,oracle,check,changes,False,"radix")
