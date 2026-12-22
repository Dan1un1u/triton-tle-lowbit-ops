"""Single-token CP=1 C8 capture. Quantize the final K, V before leaving UB."""
import torch
import triton
import triton.language as tl

from c8_graph_kv import quantize


@triton.jit
def bf16_bits(x):
    # Preserve the round at the BF16 ABI even when no BF16 load separates
    # the rotary epilogue and the new cache producer.
    u=x.to(tl.int16,bitcast=True).to(tl.int32)
    return (u << 16).to(tl.float32,bitcast=True)


@triton.jit
def pack_pair(x,y,scale,page,valid):
    j=tl.arange(0,64)
    xx=quantize(x,tl.load(scale+j))
    yy=quantize(y,tl.load(scale+j+64))
    t=tl.arange(0,32)
    lo,hi=tl.split(tl.trans(tl.reshape(xx,(2,32))))
    tl.store(page+t,lo,valid)
    tl.store(page+512*32+t,hi,valid)
    low,high=tl.split(tl.trans(tl.reshape(yy,(2,32))))
    tl.store(page+2*512*32+t,low,valid)
    tl.store(page+3*512*32+t,high,valid)


@triton.jit
def qkv_to_page(qkv,q,k,v,wq,wk,pos,cache,sk,sv,kc,vc,slot,
                PREFIX:tl.constexpr,PAGE:tl.constexpr):
    head=tl.program_id(0)
    j=tl.arange(0,64)
    offset=head*128+j
    a0=tl.load(qkv+offset)
    b0=tl.load(qkv+offset+64)
    low=a0.to(tl.float32)
    high=b0.to(tl.float32)
    # Keep the exact reduction and BF16 round points of the captured graph.
    norm=1.0/tl.sqrt(tl.sum(low*low+high*high,axis=0)*(1.0/128.0)+1e-6)
    iq=head<16
    ik=(head>=16)&(head<18)
    qw0=tl.load(wq+j,iq,0).to(tl.float32)
    qw1=tl.load(wq+j+64,iq,0).to(tl.float32)
    kw0=tl.load(wk+j,ik,0).to(tl.float32)
    kw1=tl.load(wk+j+64,ik,0).to(tl.float32)
    a=(low*norm*(qw0+kw0)).to(tl.bfloat16)
    b=(high*norm*(qw1+kw1)).to(tl.bfloat16)
    position=tl.load(pos).to(tl.int32)
    c=tl.load(cache+position*128+j)
    s=tl.load(cache+position*128+j+64)
    x=(a*c-b*s).to(tl.bfloat16)
    y=(b*c+a*s).to(tl.bfloat16)
    tl.store(q+offset,x,iq)
    tl.store(q+offset+64,y,iq)
    if head>=16:
        physical=tl.load(slot).to(tl.int32)
        token=PREFIX+physical%PAGE
        valid=(physical>=0)&(token<65*512)
        group=head%2
        start=group*128
        dest=(token//512*8+group*4)*512*32+token%512*32
        if head<18:
            tl.store(k+start+j,x)
            tl.store(k+start+j+64,y)
            pack_pair(bf16_bits(x),bf16_bits(y),sk+start,kc+dest,valid)
        else:
            tl.store(v+start+j,a0)
            tl.store(v+start+j+64,b0)
            pack_pair(a0,b0,sv+start,vc+dest,valid)


def launch(inputs,scales,packed,slot):
    qkv_to_page[(20,)](*inputs,*scales,*packed,slot,32768,128,
                       num_warps=4,multibuffer=False,enable_fp_fusion=False)


pending=None
captured=[]


def hold(*args):
    global pending
    assert pending is None
    pending=args


def consume(q,k,v,state,slot,prefix,page):
    global pending
    assert pending is not None and (prefix,page)==(32768,128)
    assert state.logical_table is not None and state.dense_nd is None
    assert all(x.data_ptr()==y.data_ptr() for x,y in zip((q,k,v),pending[1:4]))
    assert all(x.is_contiguous() and x.shape==(65,2,4,512,32) and x.dtype==torch.int8 for x in state.packed)
    assert all(x.numel()==256 and x.dtype==torch.bfloat16 and x.is_contiguous() for x in state.scales)
    assert slot.dtype in (torch.int32,torch.int64) and slot.numel()==1
    launch(pending,state.scales,state.packed,slot)
    captured.append((state,slot))
    pending=None


def proof():
    assert pending is None and len(captured)==48
    assert len({state.packed[0].data_ptr() for state,slot in captured})==48
    return len(captured)
