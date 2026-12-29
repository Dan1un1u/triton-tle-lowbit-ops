"""M160. Real INT8 MMAC and BF16 round, then compress the Down message.

Contract 0 is deliberately lossy and ONLY isolates a one-byte transfer.
Contract 16/64 uses one positive BF16 maximum per output group and
round-to-nearest-even after (127 * BF16) / maximum in FP32.
Negative group sizes specify the competing power-of-two scale contract.
"""
import torch
import triton
import triton.language as tl
from ffn_scaled import _multiply,_bf,_restore
from ffn_ratio_device import _multiplier,_round_product
from mix_norm import _parity_sum
from ffn_escape import _put,_bits
from ffn_relative import _publish,_consume
from ffn_e4m5 import _packet10,_return10


@triton.jit
def _low_byte(x,inv):
    # 12582912 has a zero low byte. Signed values are kept modulo 256.
    return tl.fma(x,inv,12582912.).to(tl.uint32,bitcast=True)&255


@triton.jit
def _header_ratio(peak):
    # M166. Valid for 0 and peaks with biased exponents in [95,158).
    # 352 = 4 * (95 - 7). The host proof checks all 8,064 positive words.
    raw=peak.to(tl.int32,bitcast=True)
    code=tl.where(peak==0.,0,((raw+65536)>>21)-379)
    step=((code+352)<<21).to(tl.float32,bitcast=True)
    r=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",
                               args=[step],dtype=tl.float32,is_pure=True,pack=1)
    return code,r*1.00000095367431640625


@triton.jit
def _lane4(Y,H,z,row,first,valid,M:tl.constexpr,G:tl.constexpr,N:tl.constexpr):
    # gfx936 v3 non-transposed MMAC, 2x4 waves. Four columns 4 apart
    # already belong to the same lane. No reduction across source rows.
    v=tl.trans(tl.reshape(z,(M,N//16,4,4)),(0,1,3,2))
    s02,s13=tl.split(tl.reshape(v,(M,N//4,2,2)))
    a,c=tl.split(s02)
    b,d=tl.split(s13)
    x=a.to(tl.float32)
    y=b.to(tl.float32)
    u=c.to(tl.float32)
    w=d.to(tl.float32)
    peak=tl.maximum(tl.maximum(tl.abs(x),tl.abs(y)),tl.maximum(tl.abs(u),tl.abs(w)))
    if G==-1304 or G==-1404:
        # The only normal step significands are 1, 5/4, 3/2 and 7/4.
        raw=peak.to(tl.int32,bitcast=True)
        code=tl.maximum(((raw+65536)>>21)-379,0)
        step=((code+352)<<21).to(tl.float32,bitcast=True)
        r=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",
                                  args=[step],dtype=tl.float32,is_pure=True,pack=1)
        inv=((r.to(tl.int32,bitcast=True)+2)&-128).to(tl.float32,bitcast=True)
    elif G==-1204:
        code,inv=_header_ratio(peak)
    else:
        exp=((peak.to(tl.int32,bitcast=True)+0x10000)>>23)-6
        code=tl.where(peak>0.,tl.maximum(1,tl.minimum(253,exp)),127)
        inv=((254-code)<<23).to(tl.float32,bitcast=True)
    q0=_low_byte(x,inv)
    q1=_low_byte(y,inv)
    q2=_low_byte(u,inv)
    q3=_low_byte(w,inv)
    delta=row[:,None]*512+first//4+tl.arange(0,N//4)[None,:]
    tl.store(H+delta,code.to(tl.uint8),valid[:,None])
    if G==-804 or G==-1204 or G==-1304 or G==-1404:
        packed=q0|(q1<<8)|(q2<<16)|(q3<<24)
        tl.store(Y.to(tl.pointer_type(tl.uint32))+delta,packed,valid[:,None])
    else:
        tl.static_assert(G==-404 and N==64)
        natural=tl.join(tl.join(q0.to(tl.uint8),q2.to(tl.uint8)),tl.join(q1.to(tl.uint8),q3.to(tl.uint8)))
        moved=tl.trans(tl.reshape(natural,(M,4,4,4)),(0,1,3,2))
        target=row[:,None]*2048+first+tl.arange(0,64)[None,:]
        tl.store(Y+target,tl.reshape(moved,(M,64)).to(tl.int8,bitcast=True),valid[:,None])


@triton.jit
def _emit(Y,H,A,S,W,row,first,valid,M:tl.constexpr,N:tl.constexpr,G:tl.constexpr,FAST:tl.constexpr,PUB:tl.constexpr):
    if N==PUB:
        col=first+tl.arange(0,N)
        if G==-1404:
            z=_restore(A,S,W,M,N,1)
        else:
            z=_bf(_restore(A,S,W,M,N,1),True)
        if G==-4010 or G==-4014:
            _packet10(Y,H,A,W,row,first,valid,M,N,-G-4000)
        elif G<=-3000:
            _publish(Y,H,z,S,row,first,valid,M,N,G==-3001)
        elif G<=-2000:
            _put(Y,H,z,row,first,valid,M,N,-G-2000)
        elif G==-404 or G==-804 or G==-1204 or G==-1304 or G==-1404:
            _lane4(Y,H,z,row,first,valid,M,G,N)
        else:
            if G==0:
                byte=(z.to(tl.uint16,bitcast=True)>>8).to(tl.uint8)
            else:
                B:tl.constexpr=-G if G<0 else G
                tl.static_assert(B==4 or B==16 or B==64)
                piece=tl.reshape(z.to(tl.float32),(M*(N//B),B))
                mx=tl.max(tl.abs(piece),axis=1)
                if G<0:
                    # BF16 mantissa code 255 is the only one that cannot
                    # use exponent - 6. Bump one BF16 ULP to get that carry.
                    bits=mx.to(tl.int32,bitcast=True)
                    exp=((bits+0x10000)>>23)-6
                    bounded=tl.maximum(1,tl.minimum(253,exp))
                    scale=tl.where(mx>0.,bounded,127)
                    inverse=((254-scale)<<23).to(tl.float32,bitcast=True)
                    ratio=piece*inverse[:,None]
                    mark=scale.to(tl.uint8)
                elif FAST:
                    # M164, guarded and checked by the caller. Only the positive
                    # peak ratio contract permits this multiplier.
                    mark=mx.to(tl.bfloat16)
                    byte=tl.reshape(_round_product(piece,_multiplier(mx)[:,None]),(M,N))
                else:
                    safe=tl.where(mx>0.,mx,1.)
                    ratio=tl.div_rn(piece*127.,safe[:,None]+tl.full((1,B),0.,tl.float32))
                    mark=mx.to(tl.bfloat16)
                if not FAST:
                    tmp=(ratio+12582912.).to(tl.int32,bitcast=True)-0x4b400000
                    byte=tl.reshape(tmp.to(tl.int8),(M,N))
                target=row[:,None]*(2048//B)+first//B+tl.arange(0,N//B)[None,:]
                tl.store(H+target,tl.reshape(mark,(M,N//B)),valid[:,None])
            tl.store(Y+row[:,None]*2048+col[None,:],byte,valid[:,None])
    else:
        x,y=tl.split(tl.trans(tl.reshape(A,(M,2,N//2)),(0,2,1)))
        left,right=tl.split(tl.trans(tl.reshape(W,(2,N//2)),(1,0)))
        _emit(Y,H,x,S,left,row,first,valid,M,N//2,G,FAST,PUB)
        _emit(Y,H,y,S,right,row,first+N//2,valid,M,N//2,G,FAST,PUB)


@triton.jit
def _tile(X,W,S,U,Y,H,t,j,M:tl.constexpr,G:tl.constexpr,FAST:tl.constexpr,PUB:tl.constexpr):
    a,s,row,e,valid=_multiply(X,W,S,t,j,M,16,64)
    w=tl.load(U+e*2048+j*256+tl.arange(0,256))
    _emit(Y,H,a,s,w,row,j*256,valid,M,256,G,FAST,PUB)


@triton.jit
def _send(X,W,S,U,Packet,Y,H,G:tl.constexpr,FAST:tl.constexpr,PUB:tl.constexpr):
    tl.static_assert(not FAST or G>0)
    tl.static_assert(PUB==64 or ((PUB==128 or PUB==256) and (G==-1204 or G<=-3000)))
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//8)
    j=pid%8
    if (t>>23)>64:
        _tile(X,W,S,U,Y,H,t,j,128,G,FAST,PUB)
    elif (t>>23)>32:
        _tile(X,W,S,U,Y,H,t,j,64,G,FAST,PUB)
    elif t>0:
        _tile(X,W,S,U,Y,H,t,j,32,G,FAST,PUB)


@triton.jit
def _decode_one(A,H,row,col,G:tl.constexpr,Step=None):
    q=tl.load(A+row*2048+col)
    if G==-4010 or G==-4014:
        v=_return10(q,H,Step,row,col,-G-4000)
    elif G<=-3000:
        v=_consume(q,H,Step,row,col)
    elif G<=-2000:
        v=_bits(q,H,row,col,-G-2000).to(tl.bfloat16,bitcast=True).to(tl.float32)
    elif G==0:
        v=(q.to(tl.uint32)<<24).to(tl.float32,bitcast=True)
    elif G==-1204:
        step=tl.load(H+row*512+col//4).to(tl.int32)
        v=q.to(tl.float32)*((step+352)<<21).to(tl.float32,bitcast=True)
    elif G==-404 or G==-804:
        if G==-404:
            slot=col//16*4+col%4
        else:
            slot=col//4
        step=tl.load(H+row*512+slot).to(tl.int32)
        v=q.to(tl.float32)*(step<<23).to(tl.float32,bitcast=True)
    elif G<0:
        step=tl.load(H+row*(2048//(-G))+col//(-G)).to(tl.int32)
        v=q.to(tl.float32)*(step<<23).to(tl.float32,bitcast=True)
    else:
        peak=tl.load(H+row*(2048//G)+col//G).to(tl.float32)
        v=_bf(q.to(tl.float32)*(peak*(1./127.)),True).to(tl.float32)
    return v


@triton.jit
def _term(A,H,Prob,Inv,route,col,G:tl.constexpr,Step=None):
    row=tl.load(Inv+route)
    prob=tl.load(Prob+route).to(tl.float32)
    return _decode_one(A,H,row,col,G,Step)*prob


@triton.jit
def _receive(A,H,Prob,Inv,Residual,Gamma,Skip,Codes,Scales,Factor:tl.constexpr,
             G:tl.constexpr,NORM:tl.constexpr,ROW:tl.constexpr,Step=None):
    pid=tl.program_id(0)
    if NORM:
        token=pid
        col=tl.arange(0,2048)
    else:
        token=pid//8
        col=pid%8*256+tl.arange(0,256)
    if ROW:
        even=_term(A,H,Prob,Inv,token*8,col,G,Step)
        odd=_term(A,H,Prob,Inv,token*8+1,col,G,Step)
        for i in tl.static_range(1,4):
            even+=_term(A,H,Prob,Inv,token*8+2*i,col,G,Step)
            odd+=_term(A,H,Prob,Inv,token*8+2*i+1,col,G,Step)
        mix=even+odd
    else:
        route=token*8+tl.arange(0,8)
        row=tl.load(Inv+route)
        prob=tl.load(Prob+route).to(tl.float32)
        v=_decode_one(A,H,row[:,None],col[None,:],G,Step)
        if NORM:
            mix=_parity_sum(v*prob[:,None],2048)
        else:
            mix=tl.sum(v*prob[:,None],axis=0)
    if G==-804 or G==-1204 or G<=-3000:
        L:tl.constexpr=2048 if NORM else 256
        mix=tl.reshape(tl.trans(tl.reshape(mix,(L//16,4,4)),(0,2,1)),(L,))
    off=token*2048+col
    if NORM:
        y=(mix*Factor).to(tl.bfloat16).to(tl.float32)
        total=y+tl.load(Residual+off).to(tl.float32)
        tl.store(Skip+off,total.to(tl.bfloat16))
        inv=tl.rsqrt(tl.sum(total*total,axis=0)*(1./2048.)+1.e-6)
        unit=(total*inv).to(tl.bfloat16).to(tl.float32)
        value=(unit*tl.load(Gamma+col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        peak2=tl.max(tl.abs(value),axis=0)
        ratio=value*(127./tl.where(peak2>0.,peak2,1.))
        yq=tl.maximum(-127.,tl.minimum(127.,ratio))
        code=((yq+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
        lo,hi=tl.split(tl.reshape(code.to(tl.uint8,bitcast=True),(1024,2)))
        packed=lo.to(tl.uint16)|(hi.to(tl.uint16)<<8)
        word=tl.arange(0,1024)
        plane=(token//256)*32+word//32
        dst=(plane*256+token%256)*32+word%32
        tl.store(Codes.to(tl.pointer_type(tl.uint16))+dst,packed,cache_modifier=".cs")
        tl.store(Scales+token,peak2*(1./127.))
    else:
        tl.store(Skip+off,mix*Factor)


def send(c,w,s,u,packet,g,info=None,fast=False,publish=64):
    escape=-2254<=g<=-2015
    relative=g in (-3000,-3001,-4010,-4014)
    assert w._ffn_panel_mode==60 and (abs(g) in (0,16,64) or g in (-4,-404,-804,-1204,-1304,-1404) or escape or relative)
    assert not fast or g>0
    assert publish==64 or ((g==-1204 or relative) and publish in (128,256))
    q=c.new_empty((65536,2048),dtype=torch.int8 if g and not (escape or relative) else torch.uint8)
    width=4 if g in (-404,-804,-1204,-1304,-1404) else abs(g)
    if g in (-4010,-4014):
        h=q.new_empty((65536,512),dtype=torch.uint8)
    elif relative:
        h=q.new_empty((65536,512),dtype=torch.int16)
    elif escape:
        h=q.new_empty((65536*3072,))
    else:
        h=c.new_empty((65536,2048//width),dtype=torch.uint8 if g<0 else torch.bfloat16) if g else None
    kernel=_send[(639*8,)](c,w,s,u,packet,q,h,g,fast,publish,num_warps=8,num_stages=2,
                         sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if info is not None: info["send"]=kernel
    return (q,h) if g else (q,)


def receive(pair,d,norm,g,info=None,row=False):
    y=torch.empty_like(d["out"])
    codes=torch.empty_like(y,dtype=torch.int8) if norm else None
    s=y.new_empty((8192,),dtype=torch.float32) if norm else None
    obj=_receive[(8192 if norm else 65536,)](pair[0],pair[1] if g else None,d["weights"],d["inverse"],
             d["skip"] if norm else None,d["next_gamma"] if norm else None,y,codes,s,d["factor"],
             g,norm,row,d["scale"] if g<=-3000 else None,
             num_warps=4 if norm else 1,num_stages=1,enable_fp_fusion=False)
    if info is not None: info["next" if norm else "mix"]=obj
    return (y,codes,s) if norm else (y,)
