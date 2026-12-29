"""M58. Two full, independently captured vLLM decode graphs, same TP1 weights.

Switch the entire vLLM entry (including output tensors) outside request timing.
No graph nodes are rewritten. The normal S296 capture and its checks run first.
"""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import decode_bridge
from backends.hygon_bw1000.graph_gemv import shared


def _counters(w):
    # Each key identifies a capture-local observer. Do not duplicate weights,
    # data tensors, raw pointers or any of the per-request measurements.
    slots={}
    def add(owner, obj, *names):
        for name in names:
            value=getattr(obj,name)
            assert type(value) in (list,int,Counter)
            slots[owner+"."+name]=(obj,name)
    add("rank",w._projections.ranked,"count")
    add("mv",w._projections,"hits")
    add("tail",w._tail,"calls")
    add("norm",w._router_norm,"sequence")
    add("hidden",w._hidden,"order")
    add("qkv",w._joint_producer,"graph")
    add("o",w._joint_producer.o_rows,"captured")
    add("route",w._wave_route,"count")
    add("pages",w._pages_next,"count")
    add("worker",w,"_packed_k_capture_hits")
    add("shared",shared,"_CAPTURE")
    # Some controls are aliases of modules in the frozen package. Only track
    # already-loaded modules. Leave compiler and allocator state independent.
    interested=dict(graph_decode="_capture_calls",graph_gemv="_capture",
                    graph_ffn="_combines",graph_runtime="_o_capture_calls",
                    bw1000_norm_rope_worker="_decode_fusions _decode_query_calls",
                    bw1000_decode_page_worker="_capture_count",
                    bw1000_matrix_value_worker="_captured",
                    bw1000_paired_gate_worker="_captured")
    for key,obj in list(sys.modules.items()):
        last=key.split(".")[-1]
        if last in interested and obj is not None:
            add(key,obj,*interested[last].split())
    return slots


def _state(slots):
    return {k:getattr(obj,attr) for k,(obj,attr) in slots.items()}


def _bind(slots,values):
    assert slots.keys()==values.keys()
    for k,(obj,attr) in slots.items():
        setattr(obj,attr,values[k])


def signature(s):
    return hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()


class Pair:
    def __init__(self,w):
        self.w=w
        assert not w._projections.shadow
        self.mode=json.loads(Path("ffn-plan.json").read_bytes())["decode_pair"]
        self.tables=[]
        self.proof={"mode":self.mode}
        self.selected=0

    def install(self):
        from vllm.compilation import cuda_graph as cg
        old=cg.CUDAGraphWrapper.__call__
        def detect(box,*args,**kwargs):
            if cg.is_forward_context_available() and shared._COUNT_CAPTURE:
                f=cg.get_forward_context()
                if (f.cudagraph_runtime_mode==cg.CUDAGraphMode.FULL and
                    box.runtime_mode==cg.CUDAGraphMode.FULL and
                    f.batch_descriptor not in box.concrete_cudagraph_entries):
                    # No extra Python dispatch around graph replay.
                    cg.CUDAGraphWrapper.__call__=old
                    return self.capture(box,f,lambda:old(box,*args,**kwargs))
            return old(box,*args,**kwargs)
        cg.CUDAGraphWrapper.__call__=detect

    def capture(self,box,f,call):
        assert not self.tables and not box.concrete_cudagraph_entries
        assert f.batch_descriptor.num_tokens==1 and not shared._NORM_CODES
        assert not torch.cuda.is_current_stream_capturing()
        self.box=box
        self.key=f.batch_descriptor
        slots=_counters(self.w)
        empty=copy.deepcopy(_state(slots))
        assert not any(empty.values()),empty
        init=f.moe_layer_index
        base=call()
        self.tables.append(box.concrete_cudagraph_entries)
        after=f.moe_layer_index
        baseline=_state(slots)
        assert baseline["rank.count"]==baseline["tail.calls"]==baseline["pages.count"]==48
        assert not shared._NORM_CODES
        oldpool=box.graph_pool
        self.pool=torch.cuda.graph_pool_handle()
        assert self.pool!=oldpool
        before=torch.cuda.memory_reserved()
        begin=time.perf_counter()
        try:
            _bind(slots,empty)
            f.moe_layer_index=init
            box.concrete_cudagraph_entries={}
            box.graph_pool=self.pool
            assert self.mode=="duplicate"
            second=call()
            self.tables.append(box.concrete_cudagraph_entries)
            assert type(second) is type(base)
            assert f.moe_layer_index==after and not shared._NORM_CODES
            observed=_state(slots)
            diffs={k:(v,observed[k]) for k,v in baseline.items() if v!=observed[k]}
            assert not diffs,diffs
            self.proof.update(counters=baseline,second_counters=observed,
                              after_moe_index=after,distinct_pool=True,
                              extra_reserved=torch.cuda.memory_reserved()-before,
                              extra_capture_seconds=time.perf_counter()-begin)
        finally:
            _bind(slots,baseline)
            f.moe_layer_index=after
            box.concrete_cudagraph_entries=self.tables[0]
            box.graph_pool=oldpool
            if oldpool is not None:
                from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
                set_graph_pool_id(oldpool)
        self.graphs=[t[self.key].cudagraph for t in self.tables]
        assert self.graphs[0] is not self.graphs[1]
        assert self.tables[0][self.key].input_addresses==self.tables[1][self.key].input_addresses
        self.proof["id"]=signature(self.proof)
        print("FFN double capture",self.mode,self.proof["id"],self.proof["extra_reserved"],flush=True)
        return base

    def check(self):
        table=self.box.concrete_cudagraph_entries
        assert table is self.tables[self.selected] and len(table)==1
        assert table[self.key].cudagraph is self.graphs[self.selected]
        assert self.graphs[self.selected] is not None
        return dict(slot=self.selected,mode=self.mode,proof=self.proof["id"])

    def select(self,index):
        assert index in (0,1) and not self.w._bw1000_active and not shared._COUNT_CAPTURE
        self.check()
        self.selected=index
        self.box.concrete_cudagraph_entries=self.tables[index]
        return self.check()


class PageWorker(decode_bridge.PageWorker):
    def load_model(self,*args,**kwargs):
        out=super().load_model(*args,**kwargs)
        self._ffn_pair=Pair(self)
        self._ffn_pair.install()
        return out
