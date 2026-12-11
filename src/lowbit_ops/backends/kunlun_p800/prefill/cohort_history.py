"""History dispatch consuming the range-ordered per-window cohort."""
from functools import lru_cache
from pathlib import Path
import math
import os

import torch
import triton
import triton.language as tl

from cohort_plan import calibration_resources, prepare_cohort
from launch_sdnn import SdnnKernel


@triton.jit
def cost_sort_key(flags,key,START:tl.constexpr,BLOCKS:tl.constexpr,TILE:tl.constexpr):
    task=tl.arange(0,BLOCKS)
    value=tl.load(flags+task).to(tl.int32)
    pairs=value-((value>>1)&0x5555)
    quads=(pairs&0x3333)+((pairs>>2)&0x3333)
    octets=(quads+(quads>>4))&0x0f0f
    fast=(octets+(octets>>8))&31
    tiles=(START+(task//32+1)*512+TILE-1)//TILE
    tl.store(key+task,task-tiles*(32-fast)*BLOCKS)


@lru_cache(maxsize=4)
def device_kernel(device,grouped,key384=False, paired=False, subgroup=False, fused=False, causal_kernel=None):
    root=Path(__file__).resolve().parent
    _,lut=calibration_resources(device)
    assert not key384 or grouped
    if fused:
        assert subgroup and paired
        name = causal_kernel or "history_q512_k384_scaled_causal_pv"
    elif subgroup:
        assert paired
        name = "history_q512_k384_subgroup32"
    elif paired:
        name = "history_q512_k384_mixed"
    else:
        name = "history_key384_tile_bound" if key384 else "history_cohort_grouped" if grouped else "history_cohort"
    kernel=SdnnKernel(name,root/(name+".xpubin"))
    kernel.history_symbol=name
    return kernel,lut


@lru_cache(maxsize=4)
def causal_columns(device,key_tile=384):
    offsets=torch.arange(3,device=device,dtype=torch.float32)*128
    positions=torch.arange(2*key_tile,device=device,dtype=torch.float32)
    columns=(positions[None,:,None]-offsets[:,None,None]).expand(-1,-1,32).reshape(-1)
    return torch.cat((columns,torch.full((32,),-1.,device=device,dtype=torch.float32)))


def build_cohort_history(q,k,v,qs,ks,numerator,denominator,upper,grouped=False,key384=False,fused=False):
    assert k.size(1) in (24576,32768) or (key384 and k.size(1) in (8192,16384))
    paired = bool(key384) and os.environ.get("FLAGOS_P800_HISTORY_PAIR_REUSE") == "1"
    subgroup = paired and os.environ.get("FLAGOS_P800_HISTORY_SUBGROUP32") == "1"
    assert not fused or subgroup
    compute,_,_=prepare_cohort(q,k,v,qs,ks,subgroup=subgroup,with_positions=fused)
    causal_kernel = None
    if fused and os.environ.get("FLAGOS_P800_CAUSAL_TILE") == "1":
        causal_kernel = (
            "p800_dma_guard_adaptive"
            if os.environ.get("FLAGOS_P800_DMA_GUARD") == "1"
            else "p800_k512_clip"
        )
    key_tile=512 if causal_kernel else 384
    p_shift=int(os.environ.get("FLAGOS_P800_PREFILL_P_SHIFT","0")) if causal_kernel=="p800_dma_guard_adaptive" else 0
    assert 0<=p_shift<=4
    anchor_offset=p_shift*math.log(2.)
    kernel,lut=device_kernel(q.device,grouped,key384,paired,subgroup,fused,causal_kernel)
    context=k.size(1)
    padded=(context+key_tile-1)//key_tile*key_tile if fused else context
    columns=causal_columns(q.device,key_tile) if fused else None
    if padded != context:
        resident_k=k.new_zeros((k.size(0),padded,k.size(2)))
        resident_v=v.new_zeros((v.size(0),padded,v.size(2)),dtype=torch.float16)
        resident_s=ks.new_zeros((ks.size(0),padded,32))
        resident_k[:,:context].copy_(k)
        resident_v[:,:context].copy_(v)
        resident_s[:,:context].copy_(ks[...,None])
    if fused:
        start=((context-q.size(1))//key_tile)*key_tile
        scaled_v=torch.empty((v.size(0),padded-start,v.size(2)),device=v.device,dtype=torch.float16)
        factor=torch.empty((v.size(0),),device=v.device,dtype=torch.float32)

        def prepare_causal_values(value):
            suffix=value[:,start:]
            extent=suffix.abs().amax(dim=(1,2))
            factor.copy_(torch.where(extent<=4094.0, 16.0, 1.0))
            torch.mul(suffix,factor.half()[:,None,None],out=scaled_v)

        prepare_causal_values(resident_v if padded!=context else v.half())
    rows = 512 if paired else 256
    short_order = os.environ.get("FLAGOS_P800_SHORT_COST_ORDER") == "1"
    use_cost_order = fused and (context == 32768 or short_order) and os.environ.get("FLAGOS_P800_PV_COST_ORDER") == "1"
    blocks = q.size(0)*q.size(1)//rows
    parallel = int(os.environ["FLAGOS_P800_PV_WAVE_WIDTH"]) if use_cost_order else 12
    cost_key=torch.empty((blocks,),device=q.device,dtype=torch.int32) if use_cost_order else None
    # The first causal window has no fully visible history.
    first_active = (q.size(0)*512//rows) if k.size(1) == 8192 else 0
    active = blocks-first_active
    ordinal=torch.arange(first_active,blocks,device=q.device,dtype=torch.int32) if grouped else None

    def run(prepare=False):
        result=compute(prepare)
        ordered_q,step,key_scale,value,center,fast,inverse=result[:7]
        if p_shift:
            center=center+anchor_offset
        if fused:
            run.shift_reference=(center,inverse)
        extra=(columns,result[7],context,scaled_v,factor) if fused else ()
        key=k
        if padded != context:
            if prepare:
                resident_k[:,:context].copy_(k)
                resident_v[:,:context].copy_(value)
                resident_s[:,:context].copy_(key_scale)
            key,value,key_scale=resident_k,resident_v,resident_s
        if fused and prepare:
            prepare_causal_values(value)
        flags = fast
        rank = fast
        if paired:
            pairs = fast.view(blocks, 2)
            if subgroup:
                flags = pairs[:,0] | (pairs[:,1] << 8)
                pairs = (pairs == 255).int()
                fast = pairs.flatten()
            else:
                flags = pairs[:,0] | (pairs[:,1] << 1)
            rank = pairs.sum(dim=1).int()
        if use_cost_order:
            assert blocks == 512
            cost_sort_key[(1,)](flags, cost_key, context-q.size(1), blocks, key_tile)
            order = torch.argsort(cost_key[first_active:]).int()
            if first_active:
                order.add_(first_active)
            schedule = (order,)
        elif grouped:
            order=torch.argsort(rank[first_active:]*blocks+ordinal).int()+first_active
            schedule=(order,)
        else:
            schedule=()
        if fused:
            run.causal_inputs=(ordered_q,key,value,step,key_scale,lut,center,flags,*schedule,*extra)
        for first in range(0,active,parallel):
            kernel(ordered_q,key,value,step,key_scale,lut,numerator,denominator,center,upper,
                   flags,*schedule,0,active,first,padded,*extra,clusters=min(parallel,active-first),cores=8)
        run.fast_tasks=fast
        return center.view_as(denominator),inverse

    run.cost_order=use_cost_order
    run.p_shift=p_shift
    run.history_symbol=kernel.history_symbol
    return run
