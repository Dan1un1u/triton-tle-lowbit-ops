"""Materialize the signed C8 cache, page biases and edge tiles for a private replay."""
import torch
import triton
import triton.language as tl


@triton.jit
def _stage(raw, dst, bias, half, START_PAGE: tl.constexpr):
    page = tl.program_id(0) // 8 + START_PAGE
    group = tl.program_id(0) % 8
    head = group // 4
    stripe = group % 4
    row = tl.arange(0,128)
    col = tl.arange(0,32)
    total = tl.full((32,),0,tl.int32)
    for block in tl.static_range(4):
        location = ((page * 8 + group) * 512 + block*128 + row[:,None])*32 + col[None,:]
        x = tl.load(raw + location)
        tl.store(dst + location,x)
        total += tl.sum(x.to(tl.int32),axis=0)
        y = x.to(tl.float16)*0.001953125
        sub = tl.arange(0,2)
        lane = tl.arange(0,16)
        index = ((((page * 2 + head) * 4 + block) * 8 + stripe * 2 + sub[None,:,None])*128
                + row[:,None,None]) * 16 + lane[None,None,:]
        tl.store(half+index,tl.reshape(y,(128,2,16)))
    tl.store(bias + (page*8 + group)*32 + col, total*128)


def attention_mask(device):
    row = torch.arange(512,dtype=torch.int32)
    mask = torch.where(row[:,None]>=row[None,:],65504.,-10000.)
    return mask.half().reshape(-1).view(torch.int8).to(device)


class Center:
    """Keep C8 V codes, channel scales and page indices. No new calibration."""
    def __init__(self,raw,scale,values):
        self.raw=raw
        self.scale=scale
        self.values=values
        assert raw.shape[0]>=64 and raw.shape[1:]==(2,4,512,32)
        assert raw.dtype==torch.int8 and raw.is_contiguous()
        self.storage=torch.empty((65+128,2,4,512,32),device=raw.device,dtype=torch.int8)
        self.half=self.storage[65:].view(torch.float16)
        self.bias_out=self.storage[64].view(torch.int32).view(-1)[:64*256]
        self.center=torch.zeros((2,128),device=raw.device,dtype=torch.bfloat16)
        self.packed=torch.zeros((2,384),device=raw.device,dtype=torch.bfloat16)
        # FP16 ULP immediately above -128 is 1/16. With floor, use the lower grid point.
        order=(torch.arange(128)*5%16)/16-128.
        self.packed[0,128:256].copy_(order.half().view(torch.bfloat16))
        self.links=[]
        self.prepare()
        self.write(0)

    def bind(self,link,wide=False):
        offset=24*1024**2
        mask=attention_mask(self.raw.device)
        link.workspace=torch.empty(offset+mask.numel(),dtype=torch.int8,device=self.raw.device)
        link.workspace[offset:].copy_(mask)
        link.scale=self.packed.view(torch.float32)
        link.phase=self.values
        self.links.append(link)

    def prepare(self):
        assert self.scale.shape==(2,128) and self.scale.dtype==torch.bfloat16
        self.packed[:,:128].copy_(self.scale)

    def write(self,start,end=32768):
        assert 0<=start<end<=32768 and start%512==end%512==0
        _stage[((end-start)//512*8,)](self.raw,self.storage,self.bias_out,self.half,start//512,
                                       num_warps=4,multibuffer=False)
        for link in self.links:
            link.phase=self.values
