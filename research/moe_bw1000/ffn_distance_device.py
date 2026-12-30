"""M238. Decoder budget only, using compact messages formed outside timing.

A packet is 16 values from a *single* 128 column panel. Transfer size is
exactly 24 bytes. This experiment cannot claim saved time for the producer.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_step_device import _factor, _flush, coded, grid
from ffn_isa import inspect
from ffn_compiler_ab import code_hash
from moe_next import binary_id
from ffn_word_distance import certify, send
import ffn_ops as ops


@triton.jit
def _byte(code,peak,m):
    a=(peak-(code&1023))<<16
    signed=a|((code&1024)<<21)
    return _flush(signed.to(tl.int32).to(tl.float32,bitcast=True),m)


@triton.jit
def _distance(Bytes,C,S,Rows:tl.constexpr,Striped:tl.constexpr):
    r=tl.program_id(0)*Rows+tl.arange(0,Rows)
    k=tl.arange(0,64)
    i=r[:,None]*288+k[None,:]
    head=tl.load(Bytes+i,k[None,:]<48,0)
    peak=head>>16
    h=(tl.max(peak,1)<<16).to(tl.float32,bitcast=True)
    step=h*(1./127.)
    tl.store(S+r,step)
    mult=_factor(tl.where(step>0.,step,1.))
    vec=()
    for j in tl.static_range(5):
        w=tl.load(Bytes+i+(j+1)*48,k[None,:]<48,0)
        z=((w>>22)&1023)|(((head>>j)&1)<<10)
        vec+=(_byte(w,peak,mult),_byte(w>>11,peak,mult),_byte(z,peak,mult))
    vec+=(_byte(head>>5,peak,mult),)
    if Striped:
        # One 128-column panel contains eight interleaved groups.
        col=(k//8)*128+k%8
        for j in tl.static_range(16):
            tl.store(C+r[:,None]*768+col[None,:]+8*j,vec[j],k[None,:]<48)
    else:
        # One 128-column panel contains eight 16-column groups.
        a=()
        for j in tl.static_range(8):
            a+=(tl.join(vec[j],vec[j+8]),)
        b=()
        for j in tl.static_range(4):
            b+=(tl.join(a[j],a[j+4]),)
        v=tl.join(tl.join(b[0],b[2]),tl.join(b[1],b[3]))
        output=tl.reshape(v,(Rows,1024))
        cols=tl.arange(0,1024)
        tl.store(C+r[:,None]*768+cols[None,:],output,cols[None,:]<768)


CHOICES=("guarded","encode","adj4","adj8","adj16","stripe4","stripe8")


def packets(h,striped):
    assert h.dtype==torch.bfloat16 and h.shape==(65536,768)
    mag=h.abs().amax(1).float()
    assert torch.isfinite(mag).all() and not ((mag>0)&(mag<2.**-118)).any()
    a=h.view(torch.int16)
    if striped: a=a.view(65536,6,16,8).transpose(2,3)
    raw=a.reshape(65536,48,16).to(torch.int32)
    u=raw&32767
    peak=u.amax(2)
    delta=peak.unsqueeze(2)-u
    clipped=int((delta>1023).sum())
    v=delta.clamp_max(1023)|((raw>>5)&1024)
    out=v.new_empty((65536,6,48))
    word=(peak<<16)|(v[:,:,15]<<5)
    for j in range(5):
        x,y,z=v[:,:,3*j:3*j+3].unbind(-1)
        out[:,j+1,:]=x|(y<<11)|(z<<22)
        word|=(z>>10)<<j
    out[:,0,:]=word
    assert out.numel()*out.element_size()==72*2**20
    # Compare actual GPU packet words to the scalar specification.
    for i in (0,65535):
        spec=[send(w) for w in (raw[i]&65535).cpu().tolist()]
        assert spec==(out[i].T.long()&0xffffffff).cpu().tolist()
    return out,clipped


def run(h,pack,name,ptr=None):
    if name in ("guarded","encode"):return coded(h,"issue" if name=="encode" else name,ptr)
    striped=name.startswith("stripe")
    rows=int(name[6:] if striped else name[3:])
    c=torch.empty_like(h,dtype=torch.int8)
    s=h.new_empty((65536,),dtype=torch.float32)
    k=_distance[(65536//rows,)](pack[striped],c,s,rows,striped,
                                  num_warps=4,num_stages=1,enable_fp_fusion=False)
    if ptr is not None:ptr[name]=k
    return c,s


def audit(h,ref,ptr,rounds=None):
    pack={}
    counts=[]
    for v in (False,True):
        pack[v],n=packets(h,v)
        counts.append(n)
    def exact(c,s):
        assert torch.equal(c,ref[0]) and torch.equal(s.view(torch.int32),ref[1].view(torch.int32))
    for name in CHOICES:
        exact(*run(h,pack,name,ptr))
    info=dict(clipped=counts,timed_output_exact=True)
    if rounds is not None:
        methods={k:lambda k=k:run(h,pack,k) for k in CHOICES}
        timing,outs=paired(methods,rounds=rounds,burst=3)
        for c,s in outs.values():exact(c,s)
        info["decode_packet"]=timing
    return info


def edge(device,ptr):
    a=torch.arange(65536,device=device,dtype=torch.int32)
    peak=1152+a%(32640-1152)
    peak=torch.where(a>62975,0,peak)
    i=torch.arange(768,device=device)
    d=torch.tensor([0,1,2,126,127,128,255,510,511,512,767,1021,1022,1023,1024,14000],
                   device=device,dtype=torch.int32)
    delta=d[(i[None,:]+a[:,None])%16]
    bits=(peak[:,None]-delta).clamp_min_(0)|((((i[None,:]//16+a[:,None])&1)<<15).int())
    h=bits.to(torch.int16).view(torch.bfloat16)
    result=audit(h,ops.encode(h),ptr)
    assert min(result["clipped"])>0
    return result


def study(paths,r,args,load):
    assert args.burst==3 and r["rounds"]>=21
    r.update(diagnostic=True,stage="M238",consumer_only=True,proof=certify(),
             packet_bytes=72*2**20,variants=CHOICES,burst=3)
    ptr={}
    grid(r,{})
    r["edge"]=edge(torch.device("cuda"),ptr)
    r["isa"]={k:inspect(v) for k,v in ptr.items()}
    r["text"]={k:code_hash(v.asm["hsaco"]) for k,v in ptr.items()}
    r["binaries"]={k:binary_id(v) for k,v in ptr.items()}
    for path in paths:
        d=load(path)
        h=ops.gate(d,ops.maps(d["counts"]))
        info=audit(h,(d["mid"],d["scale"]),ptr,r["rounds"])
        assert r["binaries"]=={k:binary_id(v) for k,v in ptr.items()}
        r["tests"].append(dict(site=d["call"],**info))
        print("M238",d["call"],info["clipped"],info["decode_packet"]["median_us"],flush=True)
    r["verified"]=True
    with Path("ffn-distance.json").open("x") as f:json.dump(r,f,allow_nan=False)
