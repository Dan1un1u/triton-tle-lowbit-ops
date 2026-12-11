"""Prepare the sampled keys and their scale factors for on-device anchoring."""
from functools import lru_cache
from pathlib import Path

import torch

from launch_sdnn import SdnnKernel


def sample_indices(context,query_count,history_only=False):
    prior=max(context-query_count,384)
    if history_only:
        # Restrict the anchor sample to the history portion processed
        # by the native kernel, including in the first active window.
        prior=prior//384*384
    return torch.cat((torch.arange(64),64+torch.arange(128)*(prior-1-64)//127))


@lru_cache(maxsize=4)
def resources(device, bounded, split_pack, vector_scale):
    root=Path(__file__).resolve().parent
    if vector_scale:
        name="history_anchor_vector_scale"
    elif split_pack:
        name="history_anchor_split_pack"
    else:
        name="history_anchor_bounds" if bounded else "history_calibrated_anchor"
    lut=torch.frombuffer(bytearray((root/"exp-table.dat").read_bytes()),dtype=torch.float32).to(device)
    return SdnnKernel(name,root/f"{name}.xpubin"),lut


def build_sampled_history(q,packed_q,k,v,qs,ks,q_panel,k_panel,numerator,mass,peak,upper=None,split_pack=False,vector_scale=False):
    queries=q.size(1)
    context=k.size(1)
    ids=sample_indices(context,queries,history_only=upper is not None)
    flat_ids=(torch.arange(k.size(0))[:,None]*context+ids[None,:]).flatten().to(q.device)
    # Use the same leading-dimension gather as KV paging.
    key_rows=k.flatten(0,1)
    if vector_scale:
        q_step_view=qs.reshape(q.size(0)//2,2,queries//64,64).transpose(1,2)
        q_panel=(q_step_view*160000.).contiguous()
        k_scale_view=ks[...,None].expand(-1,-1,32)
        k_panel=k_scale_view.contiguous()
    factor_rows=k_panel.flatten(0,1)
    sampled_keys=key_rows.index_select(0,flat_ids).reshape(k.size(0),192,k.size(2))
    sampled_factors=factor_rows.index_select(0,flat_ids).reshape(k.size(0),192,k_panel.size(2))
    value=v.half()
    rows,max_clusters=256,12
    blocks=q.numel()//(128*rows)
    start=blocks//16 if context==queries else 0
    kernel,lut=resources(q.device, upper is not None, split_pack, vector_scale)
    bounds=(upper,) if upper is not None else ()

    def run(prepare=False):
        if prepare:
            if vector_scale:
                torch.mul(q_step_view,160000.,out=q_panel)
                k_panel.copy_(k_scale_view)
            sampled_keys.view(-1,k.size(2)).copy_(key_rows.index_select(0,flat_ids))
            sampled_factors.view(-1,k_panel.size(2)).copy_(factor_rows.index_select(0,flat_ids))
            value.copy_(v)
        for first in range(start,blocks,max_clusters):
            kernel(packed_q,k,value,q_panel,k_panel,lut,numerator,mass,peak,*bounds,sampled_keys,sampled_factors,
                   0,blocks,first,context,clusters=min(max_clusters,blocks-first),cores=8)
    return run

