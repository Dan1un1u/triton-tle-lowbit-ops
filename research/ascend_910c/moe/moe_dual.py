"""Two local BF16 destinations. The other rank reads our private copy after notification."""
import ctypes as c
from hashlib import sha256
import torch
import triton
import triton.language as tl

from moe_token import WIDTH


class Slot:
    dtype=torch.bfloat16

    def __init__(self,peer,token):
        if peer.nbytes!=WIDTH*2 or token.device.type!="npu":
            raise ValueError("unrecognized one-token transfer")
        self.device=token.device
        self.slot=peer.local_slots[peer.step]

    def data_ptr(self):
        return self.slot.data_ptr()


@triton.jit
def _moe_dual_tail(raw,ids,order,row_scale,channels,probs,local,mirror,
                   N:tl.constexpr, BLOCK:tl.constexpr):
    col=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    slot=tl.arange(0,8)
    p=tl.load(probs+slot).to(tl.float32)
    src=tl.abs(tl.load(order+slot).to(tl.int32))
    expert=tl.load(ids+slot).to(tl.int32)
    a=tl.load(row_scale+src)
    b=tl.load(channels+expert[:,None]*N+col[None,:]).to(tl.float32)
    acc=tl.load(raw+src[:,None]*N+col[None,:]).to(tl.float32)
    x=(acc*a[:,None]*b).to(tl.bfloat16).to(tl.float32)
    value=tl.sum(x*p[:,None],axis=0).to(tl.bfloat16)
    tl.store(local+col,value)
    tl.store(mirror+col,value)


class Dual:
    def __init__(self,transport,block):
        if block not in (128,256,512):
            raise ValueError("unsupported store width")
        self.link=transport
        self.block=block
        self.kernel=None
        self.pending=None
        self.stores=0

    def tail(self,raw,ids,order,row_scale,channels,probs):
        if self.pending is not None:
            raise RuntimeError("incomplete one-token reduction")
        for t,size,dtype in ((raw,8*WIDTH,torch.int32),(ids,8,torch.int32),(order,8,torch.int32),
                             (row_scale,8,torch.float32),(channels,128*WIDTH,torch.bfloat16),
                             (probs,8,torch.bfloat16)):
            if t.numel()!=size or t.dtype!=dtype or t.device!=raw.device or not t.is_contiguous():
                raise RuntimeError("expected contiguous eight-expert inputs")
        out=torch.empty((1,WIDTH),device=raw.device,dtype=torch.bfloat16)
        dst=Slot(self.link.peer,out)
        obj=_moe_dual_tail[(WIDTH//self.block,)](raw,ids,order,row_scale,channels,probs,out,dst,
                        WIDTH,self.block,num_warps=4,multibuffer=False,enable_fp_fusion=False)
        if self.kernel is None:
            self.kernel=sha256(obj.asm["npubin"]).hexdigest()
        self.pending=out.data_ptr()
        self.stores+=1
        return out

    def reduce(self,partial):
        if self.pending!=partial.data_ptr():
            raise RuntimeError("unmatched local writes")
        self.pending=None
        y=torch.empty_like(partial)
        other=self.link.peer.remote_slots[self.link.peer.step]
        self.link.peer.publish()
        self.link.add((c.c_void_p*3)(partial.data_ptr(),other.data_ptr(),y.data_ptr()))
        self.link.calls+=1
        return y
