"""Exercise the three packed arithmetic changes on all finite BF16 gates."""
import torch
import triton
import triton.language as tl


@triton.jit
def _word(a,b):
    lo=a.to(tl.uint32,bitcast=True).to(tl.uint64)
    hi=b.to(tl.uint32,bitcast=True).to(tl.uint64)
    return lo | (hi<<32)


@triton.jit
def _half(a,OFFSET:tl.constexpr):
    return (a>>OFFSET).to(tl.uint32).to(tl.float32,bitcast=True)


@triton.jit
def _two_mul(a,b):
    return tl.inline_asm_elementwise("v_pk_mul_f32 $0, $1, $2",constraints="=v,v,v",
                                    args=[a,b],dtype=tl.uint64,is_pure=True,pack=1)


@triton.jit
def _two_fma(a,b,c):
    return tl.inline_asm_elementwise("v_pk_fma_f32 $0, $1, $2, $3",constraints="=v,v,v,v",
                                    args=[a,b,c],dtype=tl.uint64,is_pure=True,pack=1)


@triton.jit
def _seed(t):
    return tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",
                                    args=[t],dtype=tl.float32,is_pure=True,pack=1)


@triton.jit
def _positive(t,SIGNED:tl.constexpr):
    if SIGNED:
        return tl.inline_asm_elementwise("v_max_f32_e64 $0, 0, -$1",constraints="=v,v",
                                         args=[t],dtype=tl.float32,is_pure=True,pack=1)
    else:
        return tl.inline_asm_elementwise("v_max_f32_e32 $0, 0, $1",constraints="=v,v",
                                         args=[t],dtype=tl.float32,is_pure=True,pack=1)


@triton.jit
def _probe(Y,Constants,SIGNED:tl.constexpr,PAIR:tl.constexpr,GUARD:tl.constexpr):
    row=tl.program_id(0)*128+tl.arange(0,128)
    x=(row<<16).to(tl.float32,bitcast=True)
    y=((row+32768)<<16).to(tl.float32,bitcast=True)
    a=1.+tl.exp(-x)
    b=1.+tl.exp(-y)
    d=_word(a,b)
    # Read paired constants as data so the compiler cannot shorten the test.
    col=(row&127)*3
    scale=tl.load(Constants+col)
    strength=tl.load(Constants+col+(1 if SIGNED else 0))
    ones=tl.load(Constants+col+2)
    if PAIR:
        packed=_two_mul(d,scale)
        u=_seed(_half(packed,0))
        v=_seed(_half(packed,32))
    else:
        u=_seed(a*5.421010862427522e-20)
        v=_seed(b*5.421010862427522e-20)
    z=_two_mul(_word(u,v),strength)
    if SIGNED:
        residual=_two_fma(z,d,ones)
    else:
        residual=_two_fma(_word(0.-_half(z,0),0.-_half(z,32)),d,ones)
    result=_two_fma(residual,z,z)
    if GUARD:
        left=_positive(_half(result,0),SIGNED)
        right=_positive(_half(result,32),SIGNED)
    else:
        left=tl.where(_half(z,0)==0.,0.,_half(result,0))
        right=tl.where(_half(z,32)==0.,0.,_half(result,32))
    tl.store(Y+row,left)
    tl.store(Y+row+32768,right)


def audit(tab):
    from ffn_hcu_signed import SWITCHES
    c=torch.tensor([2.**-64,-2.**-64,1.],device="cuda",dtype=torch.float32)
    words=c[:,None].expand(3,2).contiguous().view(torch.uint64).repeat(128,1).reshape(-1)
    m=((torch.arange(65536,device="cuda")>>7)&255)!=255
    out={}
    for name,(guard,signed,wide) in dict(original=(False,False,False),**SWITCHES).items():
        dest=torch.empty_like(tab)
        k=_probe[(256,)](dest,words,signed,wide,guard,num_warps=2,enable_fp_fusion=False)
        mismatch=((dest.view(torch.int32)!=tab.view(torch.int32))&m).nonzero().flatten()
        code=k.asm["amdgcn"]
        assert code.count("v_pk_fma_f32")>=2 and "v_pk_mul_f32" in code
        value=dict(tested=int(m.sum()),mismatch=mismatch.numel(),
                   first=mismatch[:8].tolist(),signed=signed,guard=guard,pair=wide)
        print("paired inverse",name,value,flush=True)
        assert value["tested"]==65280 and value["mismatch"]==0
        out[name]=value
    return out
