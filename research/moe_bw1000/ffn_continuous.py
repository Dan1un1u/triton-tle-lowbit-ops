"""M179. Four communicated codes directly from the FP32 epilogue.

A separate algorithm diagnostic. Reference uses a second exact integer
projection of the captured inputs and does not read hardware code bytes.
"""
import torch


def before_round(d):
    from moe_replay import integer_mm
    values=torch.empty_like(d["down"],dtype=torch.float32)
    begin=0
    for i,k in enumerate(d["counts"].tolist()):
        if not k:
            continue
        rows=slice(begin,begin+k)
        part=integer_mm(d["mid"][rows],d["dw"][i])
        values[rows]=part*d["scale"].view(-1,1)[rows]*d["dws"][i].reshape(1,-1)
        begin+=k
    assert begin==65536 and torch.isfinite(values).all()
    assert torch.equal(values.bfloat16().view(torch.int16),d["down"].view(torch.int16))
    return values


def reference(d,before):
    from ffn_return import groups,ungroup
    x=before_round(d) if before else d["down"].float()
    result=[]
    headers=[]
    dec=[]
    # At most a small fraction of device memory in FP64 at any time.
    for part in x.split(4096):
        p=groups(part,4,"lane")
        peak=p.abs().amax(-1)
        bits=peak.view(torch.int32)
        e=bits>>23
        assert bool(((peak==0)|((e>=95)&(e<158))).all())
        # Cut at 1.25, 1.50, 1.75, 2.00 minus 1/128. All are binary rationals.
        z=bits&0x7fffff
        tick=sum((z>=((i<<21)-65536)).int() for i in range(1,5))
        header=torch.where(peak==0,0,e*4+tick-379)
        assert int(header.max())<=253 and int(header.min())>=0
        step=((header+352)<<21).view(torch.float32)
        inverse=(1./step.double()).float()
        # This is the *specified* truncation, independent of v_rcp.
        inverse=(inverse.view(torch.int32)&-128).view(torch.float32)
        prod=p.double()*inverse[...,None].double()
        assert float(prod.abs().max())<127.5
        q=prod.round().to(torch.int8)
        result.append(q.reshape(-1,2048))
        headers.append(header.to(torch.uint8))
        dec.append(ungroup(q.float()*step[...,None],"lane"))
    return (torch.cat(result),torch.cat(headers)),torch.cat(dec)

import triton
import triton.language as tl


@triton.jit
def _inverse_bits(A,B):
    i=tl.arange(0,256)
    x=tl.load(A+i)
    r=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",
                                args=[x],dtype=tl.float32,is_pure=True,pack=1)
    tl.store(B+i,r.to(tl.int32,bitcast=True))


def verify_inverse():
    from moe_next import binary_id
    step=((torch.arange(256,device="cuda",dtype=torch.int32)+352)<<21).view(torch.float32)
    ideal=(1./step.double()).float().view(torch.int32)
    actual=torch.empty_like(ideal)
    program=_inverse_bits[(1,)](step,actual,num_warps=1)
    assert torch.equal((actual+2)&-128,ideal&-128)
    signed=actual-ideal
    return dict(checked=step.numel(),distance=[int(signed.min()),int(signed.max())],
                code=binary_id(program),mismatches=0)
