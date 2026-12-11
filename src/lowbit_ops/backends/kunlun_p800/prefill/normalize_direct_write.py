"""Direct BF16 write-out for the compact P800 Attention layout."""

import triton
import triton.language as tl
from triton.experimental import tle

import compact_normalize_scatter_payload as scatter_payload


@triton.jit
def normalize_scatter(Source,Mass,Target,Forward,Rows:tl.constexpr,Group:tl.constexpr):
    tle.raw.call(scatter_payload.compact_normalize_scatter,(
        Source,Mass,Target,Forward,tl.program_id(0),tl.full((),Group,tl.int32),
        tl.full((),Rows,tl.int32),tl.full((),0,tl.int32),
    ))


@triton.jit
def normalize_gather(Source,Mass,Target,Inverse,Rows:tl.constexpr,Tile:tl.constexpr):
    row=tl.program_id(0)*Tile+tl.arange(0,Tile)
    dim=tl.arange(0,128)
    token=row//32
    head=row%32
    packed=(token//512)*16384+(head//8)*4096+((token%512)//64)*512+(head%8)*64+token%64
    original=tl.load(Inverse+packed)
    value=tl.load(Source+original[:,None]*128+dim[None,:])
    mass=tl.load(Mass+original)
    safe=tl.where((mass>0.0)&(mass<1.0e20),mass,1.0)
    factor=1.0/safe
    tl.store(Target+row[:,None]*128+dim[None,:],value*factor[:,None])
