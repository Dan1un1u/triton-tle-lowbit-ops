"""Shared single-site and live implementations. S296 uses the actual handoff JIT bodies."""
import torch
import triton
import triton.language as tl
from backends.hygon_bw1000 import prefill_moe as expert, graph_routing as routing
import gate_panel
import moe_next
from ffn_recipe import EXACT,routing as dispatch

TILES=639


def maps(counts):
    ends,tile_ends=expert.expert_row_tiles(counts,block_m=128)
    owner=torch.empty(TILES,device=counts.device,dtype=torch.int32)
    expert._tile_experts[(40,)](tile_ends,owner,TILES,128,num_warps=4)
    return ends,tile_ends,owner


def sorting(ids):
    ids=ids.reshape(-1).to(torch.int32).contiguous()
    order=ids.argsort()
    sid=ids.index_select(0,order)
    e=torch.arange(129,dtype=ids.dtype,device=ids.device)
    offsets=torch.searchsorted(sid,e,out_int32=True)
    return order,offsets.diff().contiguous()


def invert(order):
    inverse=torch.empty(65536,device=order.device,dtype=torch.int32)
    routing._invert_routes[(128,)](order,inverse,65536,512,num_warps=4)
    return inverse


def gate(d,meta,store=None,knobs=None):
    h=torch.empty((65536,768),device=d["x"].device,dtype=torch.bfloat16)
    k=gate_panel._square_panels[(TILES*12,)](
        d["x"],d["w"],d["xs"],d["ws"],*meta,d["order"],h,
        TILES,0,True,16,64,1,True,1,num_warps=4,num_stages=2,enable_fp_fusion=False,**(knobs or {}))
    if store is not None: store["gate"]=k
    return h


def encode(h,store=None):
    c=torch.empty_like(h,dtype=torch.int8)
    s=torch.empty(65536,device=h.device,dtype=torch.float32)
    k=gate_panel._encode_product[(4096,)](h,c,s,65536,16,
        num_warps=4,num_stages=1,enable_fp_fusion=False)
    if store is not None: store["encode"]=k
    return c,s


def down(c,s,w,ws,meta,store=None,knobs=None):
    y=torch.empty((65536,2048),device=c.device,dtype=torch.bfloat16)
    k=expert._down_projection[(TILES*16,)](c,w,s,ws,*meta,y,128,128,128,None,TILES,1,
                               num_warps=8,num_stages=2,enable_fp_fusion=False,**(knobs or {}))
    if store is not None: store["down"]=k
    return y


def merge(y,weights,inverse,factor,store=None):
    out=torch.empty((8192,2048),device=y.device,dtype=y.dtype)
    k=moe_next.mix_kernel(y,weights,inverse,out,factor,256)
    if store is not None: store["mix"]=k
    return out


def control(d,store=None):
    inv=invert(d["order"])
    h=gate(d,maps(d["counts"]),store)
    c,s=encode(h,store)
    y=down(c,s,d["dw"],d["dws"],maps(d["counts"]),store)
    out=merge(y,d["weights"],inv,d["factor"],store)
    return c,s,y,out


def forward(d,arm,store=None):
    if arm=="s296":
        return control(d,store)
    from ffn_candidate import forward as candidate
    return candidate(d,arm,store)


def full(d,arm,ids):
    if dispatch(arm) in ("bucket","bucket_maps"):
        from ffn_candidate import routed
        return routed(d,arm,ids)[-1]
    order,counts=sorting(ids)
    return forward(dict(d,order=order,counts=counts),arm)[-1]
