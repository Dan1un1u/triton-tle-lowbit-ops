"""Measured budget for exact product packetization on the tuned Gate loop.

Both x8 lanes of a 16-value message have their own aligned 64-bit and
32-bit output. Only the maximum crosses lanes. The other two planes with
omitted fields are explicitly diagnostic. No promotion via this lab entry.
"""
from copy import copy
from pathlib import Path
import json

import torch
import triton
import triton.language as tl
from triton.compiler.compiler import make_backend
from bench_five import paired
from ffn_candidate import project,mapped,restore
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from ffn_step_device import _factor,coded
from ffn_distance_device import _byte
from ffn_word_distance import certify
from ffn_producer_packet import edit,CHOICES,BASE
from ffn_isa import inspect
from ffn_compiler_ab import code_hash
from ffn_native import bucket
from moe_next import binary_id
import ffn_ops as ops


@triton.jit
def _decode(U,C,S,R:tl.constexpr,Private:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    j=tl.arange(0,128)
    off=row[:,None]*96+j[None,:]
    live=j[None,:]<96
    w=tl.load(U+12582912+off,live,0)
    a=tl.load(U+off*2,live,0)
    b=tl.load(U+off*2+1,live,0)
    # The low byte of a legal, nonnegative BF16 peak may have bit 7 set.
    # U is int32. Drop the sign extension before joining the two bytes.
    if Private:
        h=(w>>17)&32767
        peak=(tl.max(h,1)<<16).to(tl.float32,bitcast=True)
    else:
        p,q=tl.split(tl.reshape((w>>24)&255,(R,64,2)))
        group=p|(q<<8)
        h=tl.reshape(tl.join(group,group),(R,128))
        peak=(tl.max(group,1)<<16).to(tl.float32,bitcast=True)
    step=peak*(1./127.)
    tl.store(S+row,step)
    m=_factor(tl.where(step>0.,step,1.))
    if Private:
        idx=(w>>14)&7
        v4=((a>>22)&1023)|((w>>1)&1024)
        v5=((b>>22)&1023)|((w>>2)&1024)
        v7=(w>>3)&1024
        # At the last maximum the distance is zero. r[idx] = d[7].
        p01=tl.where((idx&1)==0,a,a>>11)
        p23=tl.where((idx&1)==0,b,b>>11)
        p45=tl.where((idx&1)==0,v4,v5)
        p67=tl.where((idx&1)==0,w,0)
        base=tl.where(idx<4,tl.where((idx&2)==0,p01,p23),
                     tl.where((idx&2)==0,p45,p67))&1023
    else:
        base=0
        v4=((a>>22)&1023)|((w>>12)&1024)
        v5=((b>>22)&1023)|((w>>13)&1024)
        v7=w>>11
    f0=_byte(a^base,h,m)
    f1=_byte((a>>11)^base,h,m)
    f2=_byte(b^base,h,m)
    f3=_byte((b>>11)^base,h,m)
    f4=_byte(v4^base,h,m)
    f5=_byte(v5^base,h,m)
    f6=_byte(w^base,h,m)
    f7=_byte(v7^base,h,m)
    z0=tl.join(tl.join(f0,f4),tl.join(f2,f6))
    z1=tl.join(tl.join(f1,f5),tl.join(f3,f7))
    y=tl.reshape(tl.join(z0,z1),(R,1024))
    j2=tl.arange(0,1024)
    tl.store(C+row[:,None]*768+j2[None,:],y,j2[None,:]<768)


def expected(h,lane=False):
    # Independent torch bit reference, without packet reads from this producer.
    words=h.view(torch.int16).int().reshape(-1,16)
    assert torch.isfinite(h).all()
    peak=h.abs().float().amax(1)
    assert not ((peak!=0)&(peak<2.**-118)).any()
    mag=words&32767
    p=mag.amax(1)
    codes=(p[:,None]-mag).clamp_max(1023)|((words>>5)&1024)
    a,b,c,d,e,f,g,k=codes.reshape(-1,8).unbind(1)
    lo=torch.stack((a|(b<<11)|(e<<22),c|(d<<11)|(f<<22)),1)
    hdr=torch.stack((p&255,p>>8),1).reshape(-1)
    hi=g|(k<<11)|((e>>10)<<22)|((f>>10)<<23)|(hdr<<24)
    raw=words.reshape(-1,8).to(torch.int16).view(torch.int32)
    result={"packed":torch.cat((lo.reshape(-1),hi)),
            "bytes":torch.cat((raw[:,:2].reshape(-1),raw[:,2])),
            "bound":torch.cat((raw[:,:2].reshape(-1),p.repeat_interleave(2)*65537))}


    if lane:
        rows=words.reshape(-1,8)
        mg=mag.reshape(-1,8)
        key=(mg*8+torch.arange(8,device=mg.device,dtype=mg.dtype)).amax(1)
        delta=((key>>3)[:,None]-mg).clamp_max(1023)
        z=(delta^delta[:,7:8])|((rows>>5)&1024)
        a,b,c,d,e,f,g,k=z.unbind(1)
        lo=torch.stack((a|(b<<11)|(e<<22),c|(d<<11)|(f<<22)),1)
        hi=g|((e&1024)<<1)|((f&1024)<<2)|((k&1024)<<3)|(key<<14)
        result["private"]=torch.cat((lo.reshape(-1),hi))
    return result


def variants(base,choices):
    result={}
    m=base.metadata
    b=make_backend(m.target)
    for k in choices:
        if k=="raw":h=base
        else:
            src=edit(base.asm["amdgcn"],k)
            raw=b.make_hsaco(src,m._asdict(),b.parse_options(m._asdict()))
            h=copy(base)
            h.asm=dict(base.asm,amdgcn=src,hsaco=raw)
            h.kernel=raw
            h.module=h.function=h._run=None
        fn=h[(3834,1,1)]
        assert h.n_spills==0 and h.n_regs==(149 if k=="raw" else 177)
        result[k]=(h,fn)
    return result


def study(paths,r,args,load,oracle,check):
    assert args.burst==3 and r["rounds"]>=21 and args.down_schedule=="offset5"
    r.update(stage="M249",diagnostic=True,proof=certify(),no_codes=["bytes","bound"],
             delivery="2 x 8 values, 16 bit shared header, 176 bit payload")
    lane=args.lane_packet
    choices=(*CHOICES,"private") if lane else CHOICES
    if lane:
        r.update(stage="M256",delivery="same stores, either 192 bits per pair or independent 96 bits per eight")
    fs=None
    for path in paths:
        d=load(path)
        ref=oracle(d)
        a=prepare(d,"p_u1",{})
        a["dw"]=pack_checked(d["dw"],60)
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        ptr={}
        h=project(a,seq,"p_duet",ptr)
        if fs is None:fs=variants(ptr["gate"],choices)
        assert binary_id(fs["raw"][0])==binary_id(ptr["gate"])
        # A diagnostic allocation protects a tail wider than any legitimate
        # store. Only 72 MiB are written for reduced packets.
        region=torch.full((BASE//2+128,),-133,device="cuda",dtype=torch.int32)
        def generate(k,v=a,tile=seq):
            fs[k][1](v["x"],v["w"],v["xs"],v["ws"],v["order"],tile[2],
                     region.view(torch.bfloat16),True,False,64,True,0,8)
            if k in ("reserve","raw"):
                return region[:BASE//2].view(torch.bfloat16).reshape(65536,768)
            return region[:3*BASE//8]
        target=expected(h,lane)
        target.update(raw=h,reserve=h)
        for k in choices:
            region.fill_(-133)
            y=generate(k)
            count=int((y!=target[k]).sum())
            if count:
                print("M249 mismatched",k,count,(y!=target[k]).nonzero()[:5].tolist(),flush=True)
            assert not count and torch.all(region[y.nbytes//4:]==-133)
        del target
        packet=generate("packed").clone()
        modes=("guarded","r4","r8","r16")
        separate=None
        if lane:
            separate=generate("private").clone()
            modes=("guarded","r8","lane4","lane8","lane16")
        def decode(k,v):
            if k=="guarded":return coded(v,k,ptr)
            private=k.startswith("lane")
            num=int(k[4:] if private else k[1:])
            c=torch.empty_like(d["mid"])
            s=torch.empty_like(d["scale"])
            ptr[k]=_decode[(65536//num,)](v,c,s,num,private,num_warps=4,num_stages=1,enable_fp_fusion=False)
            return c,s
        def link(k,v=a,tile=seq):
            return decode(k,generate("raw" if k=="guarded" else "private" if k.startswith("lane") else "packed",v,tile))
        def complete(k):
            order,_,inv,_,_,pack=bucket(d["ids"],2)
            tile=(None,None,pack)
            c,s=link(k,dict(a,order=order),tile)
            y=restore(c,s,a["dw"],a["dws"],tile,"p_duet")
            return ops.merge(y,d["weights"],inv,d["factor"])
        row=dict(site=d["call"],checks={},packet_exact=True)
        def verify(dst):
            c,s=dst
            assert torch.equal(c,d["mid"]),("codes",k,int((c!=d["mid"]).sum()))
            assert torch.equal(s.view(torch.int32),d["scale"].view(torch.int32)),("scale",k)
        for k in modes:
            c,s=link(k)
            verify((c,s))
            y=restore(c,s,a["dw"],a["dws"],seq,"p_duet",ptr)
            z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
            err=check(d,ref,(c,s,y,z))
            assert err["exact"] and err["ok"]
            row["checks"][k]=err
            del c,s,y,z
        for part,call in (("producer",generate),("consumer",lambda k:decode(k,h if k=="guarded" else separate if k.startswith("lane") else packet)),
                          ("handoff",link),("from_topk",complete)):
            keys=choices if part=="producer" else modes
            # Shared allocation, every captured graph is verified against
            # its eager result before the next variant overwrites it.
            times,outs=paired({k:lambda k=k:call(k) for k in keys},rounds=r["rounds"],burst=args.burst)
            if part=="producer":
                target=expected(h,lane)
                target.update(raw=h,reserve=h)
                last=keys[-1] if r["rounds"]%2 else keys[0]
                assert torch.equal(outs[last],target[last])
                for k in keys:
                    region.fill_(-133)
                    assert torch.equal(generate(k),target[k])
                del target
            else:
                for v in outs.values():
                    if part=="from_topk":assert torch.equal(v.view(torch.int16),d["out"].view(torch.int16))
                    else:verify(v)
            row[part]=times
            print(r["stage"],row["site"],part,times["median_us"],flush=True)
            del outs
        ptr.update({k:v[0] for k,v in fs.items()})
        ids={k:binary_id(v) for k,v in ptr.items()}
        if not r["tests"]:
            r.update(binaries=ids,isa={k:inspect(v) for k,v in ptr.items()},
                     text={k:code_hash(v.asm["hsaco"])for k,v in ptr.items()})
        assert ids==r["binaries"]
        r["tests"].append(row)
        del a,h,d,ref,packet,region,ptr,separate
    r["verified"]=True
    with Path("ffn-producer.json").open("x") as f:json.dump(r,f,allow_nan=False)
