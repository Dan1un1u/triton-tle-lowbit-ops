"""Vectorized packing of centered V with saturating conversion and protected edges."""
import triton
import triton.language as tl
from offset_runtime import Center as CenterBase


@triton.jit
def _blocks(raw, center, dst, half, START: tl.constexpr, TILE: tl.constexpr,
            CLAMP: tl.constexpr):
    pid = tl.program_id(0)
    # One contiguous tile per program, no repeated reloads of the center.
    group = pid // (512//TILE) % 8
    row = (pid % (512//TILE)) * TILE
    page = pid // (4096//TILE) + START
    pos = tl.arange(0, TILE)
    lane = tl.arange(0, 32)
    off = ((page*8 + group)*512 + row) * 32
    address = off + pos[:,None]*32 + lane[None,:]
    c = tl.load(center + group*32 + lane)
    x = tl.load(raw+address).to(tl.float16) - c[None,:]
    if CLAMP:
        y = tl.minimum(tl.full((),127.,tl.float16),
                       tl.maximum(tl.full((),-128.,tl.float16),x))
    else:
        y = x
    tl.store(dst+address, y.to(tl.int8))
    head = group//4
    pair = row//128
    block = (((page*2+head)*4+pair)*8+group%4*2)
    d = tl.arange(0,16)
    side = tl.arange(0,2)
    output = ((block+side[None,:,None])*128+row%128+pos[:,None,None])*16+d[None,None,:]
    z = x * tl.full((),0.001953125,tl.float16)
    tl.store(half+output,tl.reshape(z,(TILE,2,16)))


class Center(CenterBase):
    def __init__(self,raw,scale,values,tile):
        assert tile in (16,32,64,128)
        self.tile=tile
        super().__init__(raw,scale,values,bias=False)

    def write(self,start,end=32768):
        assert 0<=start<end<=32768 and start%512 == end%512 == 0
        _blocks[((end-start)*8//self.tile,)](
            self.raw,self.center,self.storage,self.half,start//512,self.tile,True,
            num_warps=4,multibuffer=False)
        for link in self.links:
            link.phase=self.values
