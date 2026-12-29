"""M139. FP16-to-FP16 W8 activation and matched byte controls.

One 1536-channel input, one 768-channel output. Diagnostic sum and plain
SwiGLU are not quantization results. Codes plus a scale have a different
output type and never enter the FP16-to-FP16 speedup.
"""
import torch
import triton
import triton.language as tl
from bench_five import paired
from moe_replay import l2
from moe_next import binary_id
from ffn_boundary_ops import _slice,_triple


@triton.jit
def _traffic(X,Y,B:tl.constexpr,ACT:tl.constexpr):
    row=tl.program_id(0)*B+tl.arange(0,B)
    for t in tl.static_range(0,768,256):
        col=t+tl.arange(0,256)
        if ACT:
            v=_slice(X,row,col)
        else:
            base=row[:,None]*1536+col[None,:]
            v=tl.load(X+base).to(tl.float32)+tl.load(X+base+768).to(tl.float32)
        tl.store(Y+row[:,None]*768+col[None,:],v)


def diagnostic(d,inp,ref,fp16,n,burst):
    assert inp.shape==(65536,1536) and inp.is_contiguous() and inp.dtype==torch.float16
    tmp=torch.empty_like(inp[:,:768],memory_format=torch.contiguous_format)
    stamp={}
    def single(k,b,w,act=None):
        y=torch.empty_like(tmp)
        if act is None:
            # A real per-row scale is formed even when only the restored
            # values leave the kernel. S is dead for a restored output.
            s=torch.empty(65536,dtype=torch.float32,device=y.device)
            fn=_triple[(65536//b,)](inp,d["order"],y,s,b,True,True,False,
                        num_warps=w,num_stages=1,enable_fp_fusion=False)
        else:
            fn=_traffic[(65536//b,)](inp,y,b,act,
                        num_warps=w,num_stages=1,enable_fp_fusion=False)
        assert stamp.setdefault(k,fn) is fn
        return y
    tasks=dict(vendor=fp16)
    for x,b,w in (("r16w4",16,4),("r4w1",4,1),("r2w1",2,1),("r8w2",8,2)):
        tasks[x]=lambda k=x,r=b,t=w:single(k,r,t)
    for k,b,w in (("r16w4",16,4),("r4w1",4,1)):
        for mode in ("add","silu"):
            key=mode+"_"+k
            tasks[key]=lambda name=key,r=b,t=w,a=mode=="silu":single(name,r,t,a)
    target=ref()
    gate,up=inp.float().chunk(2,dim=1)
    raw=(torch.nn.functional.silu(gate)*up).half()
    add=(gate+up).half()
    scale=raw.float().abs().amax(1,keepdim=True)*(1./127.)
    q=(raw.float()/torch.where(scale>0.,scale,1.)).round().clamp(-127,127)
    restored=(q*scale).half()
    del q,gate,up
    def check(key,got):
        assert got.shape==tmp.shape and got.dtype==tmp.dtype
        if key.startswith("r"):
            assert torch.equal(target.view(torch.int16),got.view(torch.int16))
            val=l2(got,restored)
        elif key.startswith("add"):
            assert torch.equal(got,add)
            val=0.
        else:
            val=l2(got,raw)
        assert val<.01,(key,val)
        return val
    errors={k:check(k,f())for k,f in tasks.items()}
    t,result=paired(tasks,rounds=n,burst=burst)
    for k,v in result.items():
        assert check(k,v)==errors[k]
    print("M139",d["call"],t["median_us"],flush=True)
    return dict(bytes=(inp.numel()+tmp.numel())*2,timing=t,
                code={k:binary_id(v) for k,v in stamp.items()},l2=errors,
                restored_modes=[k for k in tasks if k.startswith("r")])
