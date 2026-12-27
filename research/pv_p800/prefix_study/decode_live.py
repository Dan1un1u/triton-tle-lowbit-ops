"""Negative controls. Never select the branch-and-clear cases for model runs."""
import triton
import triton.language as tl
try:
    from quant_attention.decode_active import active_groups,active_words,encode_groups,pv_live,qk_pages,qk_static
except ModuleNotFoundError:  # standalone lab staged before this revision
    from decode_active import active_groups,active_words,encode_groups,pv_live,qk_pages,qk_static
from quant_attention.decode_qk_reuse import qk_reuse_query_staged
from quant_attention.decode_pv_handoff import pv_one_launch


@triton.jit
def qk_live(q,k,scores,flags,STRIDE:tl.constexpr,CLEAR:tl.constexpr):
    head,part=tl.program_id(0),tl.program_id(1)
    present=tl.load(flags+part)
    if present>0.:
        qk_reuse_query_staged(q,k,scores,STRIDE,4,True,True,True)
    else:
        # CLEAR=False is for a different bridge which will never consume these scores.
        if CLEAR:
            col=tl.arange(0,1024)
            for off in tl.static_range(4):
                dst=((part*4+off)*32+head*8)*128+col
                tl.store(scores+dst,tl.zeros((1024,),tl.float16))


@triton.jit
def pv_branch(ready,values,weights,partial,flags,STRIDE:tl.constexpr):
    head,part=tl.program_id(0),tl.program_id(1)
    present=tl.load(flags+66+part)
    if present>0.:
        pv_one_launch(ready,values,weights,partial,STRIDE)
    else:
        r=head*8+tl.arange(0,8)
        c=tl.arange(0,128)
        dst=(r[:,None]*33+part)*128+c[None,:]
        tl.store(partial+dst,tl.zeros((8,128),tl.float32))
