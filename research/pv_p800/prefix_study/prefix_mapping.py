"""Form the position, query address, step and upper bound for sorted short rows."""
import torch
import triton
import triton.language as tl


@triton.jit
def metadata(Permutation,Steps,Bound,Queries,Scales,Limits,Position,Origin,Tile:tl.constexpr,Fused:tl.constexpr,Logical:tl.constexpr):
    if Logical:
        g=tl.program_id(0)*(Tile//64)+tl.arange(0,Tile//64)
        i=g[:,None]*64+tl.arange(0,64)[None,:]
    else:
        i=tl.program_id(0)*Tile+tl.arange(0,Tile)
    src=tl.load(Permutation+i).to(tl.int32)
    sub=src%64
    token=(src//16384)*512+((src%4096)//512)*64+sub
    head=((src%16384)//4096)*8+(src%512)//64
    qid=token*32+head
    step=tl.load(Steps+src)
    limit=tl.load(Bound+src)
    tl.store(Queries+i,qid)
    tl.store(Scales+i,step)
    if Fused:
        groups=tl.program_id(0)*(Tile//64)+tl.arange(0,Tile//64)
        if Logical:
            lower=tl.min(limit,axis=1)
        else:
            lower=tl.min(tl.reshape(limit,(Tile//64,64)),axis=1)
        tl.store(Limits+groups,lower+Origin)
    else:
        tl.store(Limits+i,limit)
    tl.store(Position+i,sub+1)


def mapped(permutation,steps,bound,tile=512,origin=None,logical=False):
    assert bound.is_contiguous() and steps.is_contiguous() and permutation.is_contiguous()
    assert bound.numel()==steps.numel()==permutation.numel()==262144
    assert bound.dtype==steps.dtype==torch.float32
    fused=origin is not None
    dtype=torch.float16 if fused else torch.float32
    idx=torch.empty_like(steps,dtype=torch.int64)
    s=torch.empty_like(steps,dtype=dtype)
    p=torch.empty_like(steps,dtype=dtype)
    b=torch.empty((4096,),device=bound.device,dtype=bound.dtype) if fused else torch.empty_like(bound)
    metadata[(262144//tile,)](permutation,steps,bound,idx,s,b,p,
                             float(origin) if fused else 0.,tile,fused,logical,enable_fp_fusion=False)
    return idx,s,b,p
