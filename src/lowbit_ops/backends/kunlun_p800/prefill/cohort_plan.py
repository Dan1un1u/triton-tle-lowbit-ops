"""Device-side calibration, stable-range cohort formation, and inverse row map."""
from functools import lru_cache
import math
from pathlib import Path

import torch
from launch_sdnn import SdnnKernel

_ROWS=256
_GROUP=32
_REGION=4096
_REGIONS=64
_LN2=math.log(2.)


@lru_cache(maxsize=4)
def layout_indices(device):
    order=(torch.arange(32*8192)
           .view(16,2,16,4,2,64).permute(2,0,3,4,1,5).contiguous().view(-1))
    regions=torch.arange(_REGIONS,dtype=torch.int64)[:,None]*_REGION
    ranks=torch.arange(_REGION,dtype=torch.int64)[None,:].expand(_REGIONS,-1).contiguous()
    return order.to(device),regions.to(device),ranks.to(device)


def sample_indices(context,query_count):
    count=max(context-query_count,384)//384*384
    return torch.cat((torch.arange(64),64+torch.arange(128)*(count-1-64)//127))


def make_region_plan(maxima,masses,region_offsets,ranks,bank_bits=None, use_headroom=False):
    old_center=maxima+3.*_LN2
    # The sample contains the observed maximum, so the exact normalized
    # sample mass is at least one even at the LUT approximation boundary.
    exponent=torch.floor(torch.log2(torch.clamp(masses*.99,min=1.)))
    max_center=maxima+(4.+exponent)*_LN2
    if use_headroom:
        # Keep a margin above the 0.05 normalized mass guard.
        max_center=maxima+torch.log(torch.clamp(masses*.99,min=1.)/0.055)
    sorted_row_center,permutation=torch.sort(old_center,dim=-1)
    max_center=torch.gather(max_center,-1,permutation)
    shifted=sorted_row_center.view(-1,_ROWS//_GROUP,_GROUP)[...,-1:]
    allowed=max_center.view_as(sorted_row_center).view(-1,_ROWS//_GROUP,_GROUP).amin(-1,keepdim=True)
    shareable = shifted <= allowed
    shared = shareable.all(1,keepdim=True) if bank_bits is None else shareable
    flags = shared.int().flatten() if bank_bits is None else (
        shareable.squeeze(-1).int()*bank_bits
    ).sum(-1,dtype=torch.int32)
    row_center = max_center if use_headroom else sorted_row_center
    group_center = allowed if use_headroom else shifted
    centers=torch.where(shared,group_center,row_center.view(-1,_ROWS//_GROUP,_GROUP)).contiguous().view(_REGIONS,-1)
    inverse=torch.empty_like(permutation).scatter_(1,permutation,ranks)
    return (permutation+region_offsets).flatten(),(inverse+region_offsets).int().flatten(),centers,flags


@lru_cache(maxsize=4)
def calibration_resources(device):
    root=Path(__file__).resolve().parent
    lut=torch.frombuffer(bytearray((root/"exp-table.dat").read_bytes()),dtype=torch.float32).to(device)
    return SdnnKernel("cohort_calibrate",root/"cohort_calibrate.xpubin"),lut


def prepare_cohort(q,k,v,qs,ks,subgroup=False,with_positions=False):
    device=q.device
    program,lut=calibration_resources(device)
    native_index,offsets,ranks=layout_indices(device)
    shape=(_REGIONS,_REGION)
    bank_bits = None
    if subgroup:
        bank_bits=torch.tensor([1 << i for i in range(_ROWS//_GROUP)],device=device,dtype=torch.int32)
    assert q.shape==(32,8192,128) and k.shape[:1]==(4,)
    known=sample_indices(k.size(1),q.size(1))
    selector=(torch.arange(4,dtype=torch.int64)[:,None]*k.size(1)+known[None,:]).flatten().to(device)
    source_q=q.flatten(0,1).index_select(0,native_index)
    positions = (native_index % 512).float() + 1. if with_positions else None
    source_s=qs.flatten().index_select(0,native_index)*160000.
    dense_ks=ks[...,None].expand(-1,-1,32).contiguous()
    sample_k=k.flatten(0,1).index_select(0,selector)
    sample_ks=dense_ks.flatten(0,1).index_select(0,selector)
    value=v.half()
    maxima=torch.empty(shape,device=device)
    masses=torch.empty_like(maxima)

    def compute(prepare=False):
        if prepare:
            torch.index_select(q.flatten(0,1),0,native_index,out=source_q)
            torch.mul(qs.flatten().index_select(0,native_index),160000.,out=source_s)
            dense_ks.copy_(ks[...,None].expand_as(dense_ks))
            torch.index_select(k.flatten(0,1),0,selector,out=sample_k)
            torch.index_select(dense_ks.flatten(0,1),0,selector,out=sample_ks)
            value.copy_(v)
        program(source_q,source_s,sample_k,sample_ks,lut,maxima,masses,clusters=12,cores=8)
        indices,inverse,centers,flags=make_region_plan(maxima,masses,offsets,ranks,bank_bits,use_headroom=with_positions)
        result = (
            source_q.index_select(0,indices),source_s.index_select(0,indices),
            dense_ks,value,centers,flags,inverse
        )
        return (*result, positions.index_select(0,indices)) if with_positions else result

    return compute, maxima, masses

