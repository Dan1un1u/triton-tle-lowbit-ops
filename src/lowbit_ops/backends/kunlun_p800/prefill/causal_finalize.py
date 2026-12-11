import triton
import triton.language as tl


@triton.jit
def causal_weights(mass,upper,weight,flags,inverse_rows,W:tl.constexpr,BQ:tl.constexpr,REPAIR_TILES:tl.constexpr=False,P_SHIFT_SCALE:tl.constexpr=1.):
    head=tl.program_id(0)
    window=tl.program_id(1)
    row=tl.arange(0,W)
    base=window*32*W
    physical=base+((head//2)*(W//BQ)+row//BQ)*(2*BQ)+head%2*BQ+row%BQ
    index=tl.load(inverse_rows+physical)
    den=tl.load(mass+index)
    bound=tl.load(upper+index)
    low=~(den>=.05*P_SHIFT_SCALE)
    half_range=~((bound>=0.) & (bound<=64000.))
    invalid=~((den>0.) & (den<=4.03428793e21*P_SHIFT_SCALE))
    bad=low|half_range|invalid
    code=((tl.sum(low.to(tl.int32),0)>0).to(tl.int32) |
          ((tl.sum(half_range.to(tl.int32),0)>0).to(tl.int32)<<1) |
          ((tl.sum(invalid.to(tl.int32),0)>0).to(tl.int32)<<2))
    tl.store(weight+base+head*W+row,1./tl.where(bad,1.,den))
    if REPAIR_TILES:
        chunks_bits=0
        for chunk in tl.static_range(4):
            needs_tile=tl.sum((bad & (row//128==chunk)).to(tl.int32),axis=0)>0
            chunks_bits+=tl.where(needs_tile,1<<chunk,0)
        code=code|(chunks_bits<<4)
    tl.store(flags+window*32+head,code)


@triton.jit
def causal_values(numer,weight,output,inverse_rows,W:tl.constexpr,BQ:tl.constexpr,CHUNK:tl.constexpr):
    head=tl.program_id(1)
    window=tl.program_id(2)
    offset=tl.program_id(0)*CHUNK+tl.arange(0,CHUNK)
    row=offset//128
    channel=offset%128
    base=window*32*W
    physical=base+((head//2)*(W//BQ)+row//BQ)*(2*BQ)+head%2*BQ+row%BQ
    source=tl.load(inverse_rows+physical)
    value=tl.load(numer+source*128+channel)
    scale=tl.load(weight+base+head*W+row)
    tl.store(output+((window*W+row)*32+head)*128+channel,value*scale)
