"""Same padded slot ABI as the CP=1 vLLM-Ascend operator, one sequence only.

All positions and page IDs are live loads. The remaining CAPACITY-n slots are
written on *every* call, including the first decode after a long prefill.
"""
import hashlib
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _map(positions, pages, slots, N: tl.constexpr, CAP: tl.constexpr, PAGE: tl.constexpr,
         PAD: tl.constexpr, TILE: tl.constexpr):
    tile = tl.program_id(0)
    idx = tile*TILE + tl.arange(0,TILE)
    if N == 1:
        if tile == 0:
            pos = tl.load(positions).to(tl.int32)
            page = tl.load(pages + pos // PAGE)
            value = page * PAGE + pos % PAGE
            tl.store(slots+idx, tl.where(idx==0,value,PAD), mask=idx<CAP)
        else:
            tl.store(slots+idx,tl.full((TILE,),PAD,tl.int32),mask=idx<CAP)
    else:
        pos = tl.load(positions+idx,mask=idx<N,other=0).to(tl.int32)
        page = tl.load(pages+pos//PAGE)
        value = page * PAGE + pos % PAGE
        tl.store(slots+idx,tl.where(idx<N,value,PAD),mask=idx<CAP)


class Tiles:
    def __init__(self, worker):
        import vllm_ascend.worker.block_table as mod
        import vllm.v1.worker.block_table as impl
        import live_probe
        pins = [(mod,"68f6421241754e46b48bc1ed390740913785c8d3bbb98b3b5485a379f7e7ead4"),
                (impl,"5e85b99c15181cdb9793299924c80563ea5b3d770d8234239f2bf0e69cea4223")]
        for m,key in pins:
            assert hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() == key
        original = mod.BlockTable.compute_slot_mapping
        self.mode = ""
        self.prefill = self.decode = self.proved = 0
        self.shape = None

        def dispatch(table,num_reqs,query_start_loc,positions):
            test = self.mode=="verify"
            run = test or (self.mode in ("arg_cache","typed") and live_probe.MODE=="guard")
            n = positions.shape[0]
            if (not run or num_reqs != 1 or n not in (1,32768)
                    or table.pcp_world_size*table.dcp_world_size != 1):
                return original(table,num_reqs,query_start_loc,positions)
            pages = table.block_table.gpu
            slots = table.slot_mapping.gpu
            cap = table.max_num_batched_tokens
            assert slots.dtype==torch.int32 and slots.numel()>=cap>=n
            assert positions.ndim==slots.ndim==1 and positions.is_contiguous() and slots.is_contiguous()
            assert pages.ndim==2 and pages.stride(1)==1 and pages.dtype==torch.int32
            shape = (cap,table.block_size,mod.PAD_SLOT_ID)
            if test:
                assert query_start_loc[:2].cpu().tolist()==[0,n]
                original(table,num_reqs,query_start_loc,positions)
                expected = slots[:cap].clone()
                # Make a missing write observable, including a stale valid page.
                slots[:cap].fill_(-1001)
                self.shape=shape
            else:
                assert self.proved>=128 and self.shape==shape
            tile = 512 if n==1 else 256
            _map[(triton.cdiv(cap,tile),)](
                positions,pages,slots,n,cap,table.block_size,mod.PAD_SLOT_ID,tile,
                num_warps=4,multibuffer=False)
            if test:
                assert torch.equal(slots[:cap].cpu(),expected.cpu())
                self.proved+=1
            if n==1:
                self.decode+=1
            else:
                self.prefill+=1
        mod.BlockTable.compute_slot_mapping=dispatch

    def report(self,status):
        return dict(status,slots_prefill=self.prefill,slots_decode=self.decode,
                    slots_verified=self.proved,slots_shape=self.shape)
