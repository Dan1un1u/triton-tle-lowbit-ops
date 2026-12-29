"""M163. Bound the actual gfx936 reciprocal rather than assuming a ULP."""
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
import ffn_exact_ratio as exact


@triton.jit
def _multiplier(peak):
    safe=tl.where(peak>0.,peak,1.)
    word=safe.to(tl.int32,bitcast=True)
    shifted=((260-(word>>23))<<23).to(tl.float32,bitcast=True)
    r=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",
                               args=[safe],dtype=tl.float32,is_pure=True,pack=1)
    return tl.where((word&0x7f0000)==0x7e0000,shifted,r*127.000244140625)


@triton.jit
def _round_product(x,m):
    return (tl.fma(x,m,12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)


@triton.jit
def _coded(X,Peak,Y,Z,M,B:tl.constexpr):
    row=tl.program_id(0)
    off=row*B+tl.arange(0,B)
    x=tl.load(X+off).to(tl.float32)
    a=tl.load(Peak+row).to(tl.float32)
    y=_multiplier(a+tl.full((B,),0.,tl.float32))
    q=_round_product(x,y)
    base=x*(127./tl.where(a>0.,a,1.))
    z=(base+12582912.).to(tl.int32,bitcast=True)-0x4b400000
    tl.store(Y+off,q)
    tl.store(Z+off,z.to(tl.int8))
    tl.store(M+off,y)


def expected():
    a=np.arange(128,256,dtype=np.int64)[:,None]
    delta=np.arange(1153,dtype=np.int64)[None,:]
    b=128+((a-delta)%128)
    d=(b-a+delta)//128
    den=a<<d
    n=b*127
    i,j=np.divmod(n,den)
    q=i+((2*j>den)|((2*j==den)&((i&1)>0)))
    assert q.min()==0 and q.max()==127 and np.all(q[:,0]==127) and (d<=9).all()
    return q.astype(np.int8)


def study(report):
    from moe_next import binary_id
    result={k:report[k] for k in ("study","bus","index")}
    bins=exact.prove()
    table=expected()
    result.update(diagnostic=True,mathematical=bins,peak_exponents=[exact.MIN_E-127,exact.MAX_E-127],
                  width=table.shape[1],verified=False,baseline_mismatches=0,mismatches=0,
                  signed_pairs=0,zero_cases=0)
    bounds=[]
    for exp in range(exact.MIN_E,exact.MAX_E,4):
        hi=min(exp+4,exact.MAX_E)
        w=np.arange(exp*128,hi*128,dtype=np.int32)
        words=w[:,None]-np.arange(table.shape[1],dtype=np.int32)[None,:]
        gold=np.tile(table,(hi-exp,1))
        raw=np.zeros((2*len(w)+1,2048),dtype=np.int16)
        raw[:len(w),:words.shape[1]]=words
        raw[len(w):-1,:words.shape[1]]=words-32768
        want=np.zeros(raw.shape,dtype=np.int8)
        want[:len(w),:words.shape[1]]=gold
        want[len(w):-1,:words.shape[1]]=-gold
        p=torch.from_numpy(np.r_[w,w,0].astype(np.int16)).cuda().view(torch.bfloat16)
        x=torch.from_numpy(raw).cuda().view(torch.bfloat16)
        q=torch.empty_like(x,dtype=torch.int8)
        z=torch.empty_like(q)
        m=torch.empty_like(x,dtype=torch.float32)
        h=_coded[(len(raw),)](x,p,q,z,m,2048,num_warps=8,num_stages=1,enable_fp_fusion=False)
        assert result.setdefault("code",binary_id(h))==binary_id(h)
        asm=h.asm["amdgcn"]
        result["static"]={s:asm.count(s) for s in ("v_rcp_f32","v_fma_f32","v_pk_fma_f32","v_div_fixup_f32")}
        assert result["static"]["v_rcp_f32"]>0
        observed=m.view(torch.int32).cpu().numpy()
        assert np.all(observed==observed[:,0,None]) and np.array_equal(observed[:len(w)],observed[len(w):-1])
        for word,mult in zip(w,observed[:len(w),0],strict=True):
            if word%128!=126: bounds.append(exact.check_multiplier(int(word),int(mult)))
            else: assert exact.check_multiplier(int(word),int(mult))==0
        result["mismatches"]+=int(np.count_nonzero(want!=q.cpu().numpy()))
        result["baseline_mismatches"]+=int(np.count_nonzero(want!=z.cpu().numpy()))
        result["signed_pairs"]+=2*words.size
        result["zero_cases"]+=raw.size-2*words.size
    assert result["mismatches"]==0 and len(bounds)==127*(exact.MAX_E-exact.MIN_E)
    result["biased_factor_error"]=[float(min(bounds)),float(max(bounds))]
    result["verified"]=True
    Path("ffn-ratio.json").write_text(json.dumps(result,allow_nan=False)+"\n")
    print("M163",result["signed_pairs"],result["mismatches"],result["baseline_mismatches"],
          result["biased_factor_error"],flush=True)
