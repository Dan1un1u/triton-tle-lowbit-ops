"""Incremental staging for the audited one-sequence, append-only 8K schedule.

One reusable K/V scratch per layer and a single FP16 tail and split buffer.
Past pages are read only from chunk 2, incrementally appended for chunks 3/4,
and never used again after prefill. All storage belongs to this worker.
"""
from copy import copy
import math

import torch
from runtime import Workspace, _prepare


class Residency:
    def __init__(self, ws):
        assert ws.prefix > 0 and ws.suffix == 0 and ws.epi and ws.e4
        self.dev=ws.key.device
        self.sig=(ws.recipe,ws.block,ws.cols,ws.scale)
        self.slots={}
        self.partial=ws.state
        self.lse=ws.lse
        self.linear=torch.arange(512,dtype=torch.int32,device=self.dev)
        self.floating=torch.empty((512,64,4,128),dtype=torch.float16,device=self.dev)
        self.proto=copy(ws)
        for k in ("q","k","v","table","seq","hist","key","value","scales","meta","linear","state","lse"):
            setattr(self.proto,k,None)
        self.begin()

    def begin(self):
        self.processed={}

    def allocate(self):
        shape=(512,64,4,128)
        return (torch.empty(shape,device=self.dev,dtype=torch.int8),
                torch.empty(shape,device=self.dev,dtype=torch.int8),
                torch.empty(512*256+1024,device=self.dev,dtype=torch.float32),
                torch.empty_like(self.floating[:self.proto.prefix]),
                torch.empty(1024,dtype=torch.float32,device=self.dev))

    def view(self,data,layer):
        q,k,v,t,l,off,ctx,scale=data
        assert ctx in (16384,24576,32768) and q.codes.shape==(8192,32,128)
        assert k.codes.stride()[1:]==(128,8192,1) and v.codes.stride()[1:]==(1,8192,64)
        assert t.is_contiguous() and t.size(1)>=ctx//64 and q.codes.device==self.dev
        assert l.numel()==1 and off.numel()==2 and (q.bits,k.bits,v.bits)==(8,8,8)
        assert self.sig[3]==scale
        if layer not in self.slots:
            self.slots[layer]=self.allocate()
        ws=copy(self.proto)
        ws.q,ws.k,ws.v,ws.table,ws.seq=q,k,v,t,l
        ws.context=ctx
        n=ws.pages=ctx//64
        ws.key,ws.hist,ws.scales,ws.first,ws.center=self.slots[layer]
        ws.linear,ws.value,ws.state,ws.lse=self.linear,self.floating,self.partial,self.lse
        ws.meta=ws.scales[n*256:n*256+1024]
        return ws

    @staticmethod
    def stage(ws):
        if ws.context==16384:
            ws.calibrate()
            ws.stage()
            ws.center.copy_(ws.meta)
            ws.first.copy_(ws.value[:ws.prefix])
            return
        prev=ws.pages-128
        ws.meta.copy_(ws.center)
        ws.value[:ws.prefix].copy_(ws.first)
        k,v=ws.k,ws.v
        # Encode only the new chunk. Every new page can participate in the
        # floating causal segment now and become historical in the next chunk.
        _prepare[(8192*4//ws.block,128//ws.cols)](
            k.codes,v.codes,k.scales,v.scales,ws.table[:,prev:],
            ws.key[prev:],ws.hist[prev:],ws.value[prev:],ws.scales[prev*256:],ws.meta,
            8192,k.codes.stride(0),v.codes.stride(0),k.scales.stride(0),v.scales.stride(0),
            ws.scale*math.log2(math.e),ws.e4,0,0,ws.block,ws.cols,ws.major,ws.epi,
            num_warps=4)

    def run(self,data,out,layer):
        ws=self.view(data,layer)
        ctx=ws.context
        assert self.processed.get(layer,8192)==ctx-8192
        self.stage(ws)
        ws.launch(0,out)
        ws.launch(1,out)
        self.processed[layer]=ctx
        return ws

    def allocated_bytes(self):
        return sum(t.numel()*t.element_size() for slot in self.slots.values() for t in slot)
