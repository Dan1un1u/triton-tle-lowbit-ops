"""M175. Exact 12-bit main message with sparse exponent escape bytes.

A static exponent window removes the online maximum. The fast 4-bit
field is 1..15, with zero requesting an 8-bit exponent at the same
logical position. Unwritten slots in the side plane have no semantics.
Unlike cols3x4 on T150 this is BEFORE the eight route contributions
are reduced. No cross-device communication takes place here.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _put(Y,H,z,row,first,valid,M:tl.constexpr,N:tl.constexpr,TOP:tl.constexpr):
    tl.static_assert(TOP>=15 and TOP<=254)
    bits=z.to(tl.uint16,bitcast=True).to(tl.int32)
    # The low 7 mantissa bits and the sign are unchanged.
    payload=(bits&127)|((bits>>8)&128)
    exponent=(bits>>7)&255
    delta=exponent-(TOP-15)
    mark=tl.where((delta>0)&(delta<16),delta,0)
    # Consecutive groups of eight: (0,4), (1,5), (2,6), (3,7).
    pair=tl.trans(tl.reshape(mark,(M,N//8,2,4)),(0,1,3,2))
    lo,hi=tl.split(tl.reshape(pair,(M,N//2,2)))
    code=lo|(hi<<4)
    i=row[:,None]*2048+first+tl.arange(0,N)[None,:]
    slot=row[:,None]*1024+first//2+tl.arange(0,N//2)[None,:]
    tl.store(Y+i,payload.to(tl.uint8),valid[:,None])
    tl.store(H+slot,code.to(tl.uint8),valid[:,None])
    tl.store(H+65536*1024+i,exponent.to(tl.uint8),valid[:,None]&(mark==0))


@triton.jit
def _bits(q,H,row,col,TOP:tl.constexpr):
    slot=col//8*4+col%4
    code=tl.load(H+row*1024+slot).to(tl.int32)
    n=(code>>(col&4))&15
    over=tl.load(H+65536*1024+row*2048+col,n==0,0).to(tl.int32)
    exponent=tl.where(n==0,over,n+TOP-15)
    p=q.to(tl.int32)
    return (((p&128)<<8)|(exponent<<7)|(p&127)).to(tl.uint16)


@triton.jit
def _unpack(Q,H,X,TOP:tl.constexpr):
    i=tl.program_id(0)*1024+tl.arange(0,1024)
    u=_bits(tl.load(Q+i),H,i//2048,i%2048,TOP)
    tl.store(X+i,u.to(tl.int16,bitcast=True))


@triton.jit
def _pack_sweep(B,Q,H,TOP:tl.constexpr):
    r=tl.arange(0,32)
    first=tl.program_id(0)*64
    i=r[:,None]*2048+first+tl.arange(0,64)[None,:]
    z=tl.load(B+i).to(tl.bfloat16,bitcast=True)
    _put(Q,H,z,r,first,r<32,32,64,TOP)


def check_all(device,top):
    """Exercise every BF16 bit pattern, including signed zeros and NaNs."""
    b=torch.arange(65536,device=device,dtype=torch.int32).to(torch.int16)
    q=torch.empty_like(b,dtype=torch.uint8)
    h=q.new_empty((65536*1024+65536,))
    out=torch.empty_like(b)
    _pack_sweep[(32,)](b,q,h,top)
    _unpack[(64,)](q,h,out,top)
    wrong=int((b!=out).sum())
    assert not wrong
    return dict(patterns=b.numel(),mismatch=wrong)


def audit(d,pair,top):
    raw=d["down"].view(torch.int16)
    q,h=pair
    result=torch.empty_like(raw)
    _unpack[(raw.numel()//1024,)](q,h,result,top)
    restored=int((raw!=result).sum())
    bits=raw.int()&65535
    exp=(bits//128)%256
    nibble=torch.where((exp>top-15)&(exp<=top),exp+15-top,0)
    data=((bits%128)+(bits//32768)*128).to(torch.uint8)
    a,b=nibble.reshape(-1,8).split(4,dim=1)
    headers=(a+b*16).to(torch.uint8).reshape(-1)
    markers=headers.numel()
    alt=h[markers:].view_as(exp)
    bad=(exp!=alt)&(nibble==0)
    wrong=[int((q!=data).sum()),int((h[:markers]!=headers).sum()),int(bad.sum()),restored]
    escapes=int((nibble==0).sum())
    assert not any(wrong),wrong
    return result.view(torch.bfloat16),dict(escapes=escapes,wrong=wrong,high=top,
        logical_bytes=q.numel()+markers+escapes,storage_bytes=q.numel()+h.numel())


def same(a,b):
    # Ignore uninitialized bytes outside the specified escape mask.
    aq,ah=a
    bq,bh=b
    return torch.equal(aq,bq) and graph_equal(ah,bh)


def graph_equal(ah,bh):
    if ah.dtype!=torch.uint8 or ah.shape!=(65536*3072,): return torch.equal(ah,bh)
    if ah.shape!=bh.shape or ah.dtype!=bh.dtype: return False
    n=65536*1024
    if not torch.equal(ah[:n],bh[:n]): return False
    mask=ah[:n].view(-1,4)
    esc=torch.cat((mask&15,mask>>4),dim=1).reshape(-1)==0
    return not bool(((ah[n:]!=bh[n:])&esc).any())
