"""M166. Sign, zero, reciprocal and threshold audit before the timed graph."""
import numpy as np
import torch
import triton
import triton.language as tl
from ffn_return_kernel import _low_byte,_header_ratio
import ffn_lane_scale as spec


@triton.jit
def _probe(X,Peak,Code,Negative,Label,Multiplier,W:tl.constexpr):
    pid=tl.program_id(0)
    row=pid//(1280//W)
    j=pid*W+tl.arange(0,W)
    peak=tl.load(Peak+row).to(tl.float32)
    x=tl.load(X+j).to(tl.float32)
    label,inv=_header_ratio(peak+tl.full((W,),0.,tl.float32))
    tl.store(Code+j,_low_byte(x,inv).to(tl.uint8))
    tl.store(Negative+j,_low_byte(-x,inv).to(tl.uint8))
    tl.store(Label+j,label.to(tl.uint8))
    tl.store(Multiplier+j,inv)


def table():
    a=np.arange(128,256,dtype=np.int64)[:,None]
    delta=np.arange(1280,dtype=np.int64)[None,:]
    b=128+((a-delta)%128)
    d=(b-a+delta)//128
    units=np.array([spec.units(i) for i in range(128,256)])[:,None]
    den=units<<d
    q=(8*b+den)//(2*den)
    assert q.min()==0 and q.max()==127 and d.max()==10
    return q.astype(np.int8)


def grid():
    from moe_next import binary_id
    proof=spec.prove()
    labels=table()
    errors=[]
    N=0
    bad=0
    zeros=0
    for e in range(spec.MIN_E,spec.END_E,7):
        count=min(7,spec.END_E-e)
        peaks=np.arange(e*128,(e+count)*128,dtype=np.int16)
        p=np.r_[peaks,np.int16(0)].astype(np.int16)
        label=np.array([spec.header(int(a)) for a in p],dtype=np.uint8)
        want=np.zeros((p.size,1280),dtype=np.int8)
        want[:-1]=np.tile(labels,(count,1))
        values=np.zeros_like(want,dtype=np.int16)
        values[:-1]=peaks[:,None]-np.arange(1280,dtype=np.int16)[None,:]
        x=torch.from_numpy(values).cuda().view(torch.bfloat16)
        a=torch.from_numpy(p).cuda().view(torch.bfloat16)
        q=torch.empty_like(x,dtype=torch.uint8)
        neg=torch.empty_like(q)
        h=torch.empty_like(q)
        m=torch.empty_like(x,dtype=torch.float32)
        k=_probe[(q.numel()//256,)](x,a,q,neg,h,m,256,num_warps=4,num_stages=1,enable_fp_fusion=False)
        assert proof.setdefault("probe",binary_id(k))==binary_id(k)
        assert "v_rcp_f32" in k.asm["amdgcn"]
        assert np.all(h.cpu().numpy()==label[:,None])
        raw=m.view(torch.int32).cpu().numpy()
        assert np.all(raw==raw[:,0,None])
        for signed,r in zip(label,raw[:,0],strict=True):
            errors.append(spec.check_inverse(int(signed),int(r)))
        bad+=int(np.count_nonzero(q.cpu().numpy().view(np.int8)!=want))
        bad+=int(np.count_nonzero(neg.cpu().numpy().view(np.int8)!=-want))
        N+=2*peaks.size*1280
        zeros+=2*1280
    assert bad==0
    return dict(proof=proof,normal_signed=N,zero_peak=zeros,mismatches=bad,
                inverse_offset=[float(min(errors)),float(max(errors))])
