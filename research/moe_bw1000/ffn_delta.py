"""M115. 12-bit Gate wire format, lossless after full-row INT8 coding.

Keep two sign/magnitude gap codes in three bytes; L and H are separate
planes. This is intentionally an internal representation, never an output
format for BF16 consumers. A clipped endpoint must round to activation
code 0 for every larger row peak. See ffn_delta_bound.py for the finite domain.
"""
import torch
import triton
import triton.language as tl
from ffn_one_scale import _project, _insert, crossover, direct


@triton.jit
def _produce(X,W,S,U,O,L,H,T,t,j,M:tl.constexpr,KIND:tl.constexpr):
    r=tl.arange(0,M)
    rows=(t&65535)+r
    live=r<(t>>23)
    i=tl.load(O+rows,live,0).to(tl.int32)//8
    x=X+i[:,None]*2048+tl.arange(0,64)[None,:]
    y=_project(x,W,S,U,(t>>16)&127,tl.load(S+i),j,M)
    bits=y.to(tl.uint16,bitcast=True).to(tl.int32)
    mag=bits&32767
    top=tl.max(mag,axis=1)
    tl.store(T+j*65536+rows,top,live)
    off=rows[:,None]*768+j*128+tl.arange(0,128)[None,:]
    if KIND==0:
        tl.store(L+off,y,live[:,None])
    else:
        if KIND!=2:
            d=tl.minimum(top[:,None]-mag,1023)
        else:
            # Each 1024-code slab keeps itself and its predecessor.
            d=tl.maximum(mag-((top[:,None]&31744)-1024),0)
        tl.store(L+off,d,live[:,None])
        high=(d>>8)|((bits>>12)&8)
        if KIND==3:
            a,b=tl.split(tl.trans(tl.reshape(high,(M,2,64)),(0,2,1)))
        else:
            a,b=tl.split(tl.reshape(high,(M,64,2)))
        tl.store(H+rows[:,None]*384+j*64+tl.arange(0,64)[None,:],a|(b<<4),live[:,None])


@triton.jit
def _delta(X,W,S,U,O,P,L,H,T,KIND:tl.constexpr):
    tid=tl.program_id(0)
    t=tl.load(P+tid//6)
    j=tid%6
    n=t>>23
    if n>64:
        _produce(X,W,S,U,O,L,H,T,t,j,128,KIND)
    elif n>32:
        _produce(X,W,S,U,O,L,H,T,t,j,64,KIND)
    elif n>0:
        _produce(X,W,S,U,O,L,H,T,t,j,32,KIND)


@triton.jit
def _codes(L,H,T,C,S,KIND:tl.constexpr,R:tl.constexpr,UNROLL:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    maxbits=tl.zeros((R,),tl.int32)
    peaks=()
    for j in tl.static_range(0,6):
        z=tl.load(T+j*65536+rows).to(tl.int32)
        peaks+=(z,)
        maxbits=tl.maximum(maxbits,z)
    scale=maxbits.to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)*(1./127.)
    tl.store(S+rows,scale)
    safe=tl.where(scale>0.,scale,1.)
    inv=1./safe
    col=tl.arange(0,128)
    for j in tl.static_range(0,6):
        off=rows[:,None]*768+j*128+col[None,:]
        lo=tl.load(L+off)
        if KIND==0:
            y=lo
        else:
            if UNROLL:
                hi=tl.load(H+rows[:,None]*384+j*64+tl.arange(0,64)[None,:]).to(tl.int32)
                if KIND==3:
                    nibble=tl.reshape(tl.trans(tl.join(hi&15,hi>>4),(0,2,1)),(R,128))
                else:
                    nibble=tl.reshape(tl.join(hi&15,hi>>4),(R,128))
            else:
                hi=tl.load(H+rows[:,None]*384+j*64+(col//2)[None,:]).to(tl.int32)
                nibble=hi>>((col&1)[None,:]*4)
            d=lo.to(tl.int32)|((nibble&7)<<8)
            if KIND!=2:
                w=peaks[j][:,None]-d
            else:
                w=((peaks[j][:,None]&31744)-1024)+d
            y=(w|((nibble&8)<<12)).to(tl.uint16).to(tl.bfloat16,bitcast=True)
        tl.store(C+off,_insert(y,safe,inv))


@triton.jit
def _endpoints(C,D:tl.constexpr):
    # Exhaust all possible BF16 peak words, including an unsafe negative control.
    p=tl.program_id(0)*128+tl.arange(0,128)
    m=tl.minimum(p+D,32639)
    x=(m-D).to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)
    scale=m.to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)*(1./127.)
    a=x[:,None]*tl.where(tl.arange(0,2)[None,:]==0,1.,-1.)
    tl.store(C+p[:,None]*2+tl.arange(0,2)[None,:],_insert(a,scale,1./scale))


CASES={"header":[0,16,0],"gap":[1,16,0],"joined":[1,16,1],"slab":[2,16,1],
       "half":[3,16,1]}


def output(d,meta,key,ptr=None,poison=False):
    if key=="tier61": return direct(d,meta,key)
    kind,rows,unroll=CASES[key]
    dev=d["x"].device
    lo=torch.empty((65536,768),device=dev,dtype=torch.uint8 if kind else torch.bfloat16)
    hi=torch.empty((65536,384 if kind else 1),device=dev,dtype=torch.uint8)
    top=torch.empty((6,65536),device=dev,dtype=torch.int16)
    c=torch.empty_like(d["mid"])
    s=torch.empty_like(d["scale"])
    if poison:
        top.fill_(32767)
        c.fill_(-128)
        s.fill_(float("nan"))
    first=_delta[(639*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],meta[2],
                   lo,hi,top,kind,num_warps=8,num_stages=2,enable_fp_fusion=False)
    second=_codes[(65536//rows,)](lo,hi,top,c,s,kind,rows,unroll,
                                  num_warps=4,num_stages=1,enable_fp_fusion=False)
    if ptr is not None: ptr.extend([first,second])
    return c,s


def study(paths,r,args,*ops):
    from ffn_delta_bound import bound
    from ffn_deferred import measure
    r["deferred"]=measure(r["reference"]["encode"])
    dst=torch.empty((32768,2),dtype=torch.int8,device="cuda")
    r["endpoints"]={}
    for distance in (1022,1023,1024):
        peak,word=bound(distance)
        _endpoints[(256,)](dst,distance,enable_fp_fusion=False)
        count=int(torch.count_nonzero(dst[:32640-distance]))
        assert (count>0)==(distance==1022)
        r["endpoints"][distance]=dict(worst=float(peak),word=word,not_zero=count)
    crossover(paths,r,args,*ops,CASES,output,"delta")
