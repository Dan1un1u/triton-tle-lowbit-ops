"""Debug-only record of actual BF16 inputs, independent of both cache writers."""
import torch
import triton
import triton.language as tl


@triton.jit
def record(k,v,slot,out):
    pos = tl.load(slot).to(tl.int32)
    i = tl.arange(0,256)
    a = tl.load(k+i)
    b = tl.load(v+i)
    tl.store(out+(pos%128)*256+i,a,pos>=0)
    tl.store(out+128*256+(pos%128)*256+i,b,pos>=0)


def store(k,v,slot,out):
    assert out.shape==(2,128,256) and out.dtype==k.dtype==v.dtype==torch.bfloat16
    assert out.is_contiguous()
    record[(1,)](k, v, slot, out, num_warps=4, multibuffer=False)
