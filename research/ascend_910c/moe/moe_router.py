"""Fused BF16 router selection. Inspect expert order as well as probabilities."""
from __future__ import annotations
import torch
from moe_bins import invoke

AUX = {}


def table(device):
    if device not in AUX:
        ids = list(range(128))*16
        offset = [(row*256+i*2)*4 for row in range(16) for i in range(8)]
        AUX[device] = torch.tensor(ids+offset+[o+4 for o in offset],
                                   dtype=torch.int32,device=device).contiguous()
    return AUX[device]


def select(name,x):
    assert x.is_contiguous() and x.shape==(32768,128) and x.dtype==torch.bfloat16
    assert name in ("raw","sum","group","pair","sum8","pair8","fast")
    scores = torch.empty((32768,8),dtype=x.dtype,device=x.device)
    indices = torch.empty_like(scores,dtype=torch.int32)
    invoke("moe_topk","moe_topk_"+name,48,x,scores,indices,table(x.device))
    return scores,indices
