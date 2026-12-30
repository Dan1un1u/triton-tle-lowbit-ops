"""M58. Two full, independently captured vLLM decode graphs, same TP1 weights.

Switch the entire vLLM entry (including output tensors) outside request timing.
No graph nodes are rewritten. For the M84 control we can reverse physical
capture order without changing graph selection or the per-request labels.
"""
from collections import Counter
import copy
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
import decode_bridge
from backends.hygon_bw1000.graph_gemv import shared


def _counters(w):
    # Each key identifies a capture-local observer. Do not duplicate weights,
    # tensors or any per-request measurements. Panel owners are shared. Only
    # the empty, per-graph set of visited panels needs a fresh instance.
    slots={}
    def add(owner, obj, *names):
        for name in names:
            value=getattr(obj,name)
            assert type(value) in (list,int,Counter) or (owner=="panel" and type(value) is set)
            slots[owner+"."+name]=(obj,name)
    add("rank",w._projections.ranked,"count")
    add("mv",w._projections,"hits")
    add("panel",w._projections.panels,"captures")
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


def _public(counts):
    # No pointer values in proof files or log output.
    return {k:len(v) if k=="panel.captures" else v for k,v in counts.items()}


def signature(s):
    return hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()


class Pair:
    def __init__(self,w):
        self.w=w
        assert not w._projections.shadow
        plan=json.loads(Path("ffn-plan.json").read_bytes())
        self.mode=plan["decode_pair"]
        self.reverse=plan.get("candidate_first",False)
        self.standalone=bool(plan.get("standalone"))
        self.pairs=plan.get("pool_pairs",1)
        self.tables=[]
        self.proof={"mode":self.mode,"capture_slots":[1,0] if self.reverse else [0,1]}
        from ffn_recipe import physical
        self.packed=plan.get("packed_decode")
        from ffn_product_link import MODES
        self.product=self.packed in MODES
        self.mirror=plan.get("mirror_product")
        if self.mirror:
            assert self.product and self.mode=="rgt" and self.pairs==1 and not self.reverse and not self.standalone
            from ffn_product_link import capture_slots
            order=capture_slots(plan.get("prior_first",False))
            self.proof.update(capture_slots=order,prior_control=self.mirror["report"])
        layout=physical(plan["arms"],self.packed)
        self.stage=layout if plan.get("pack_per_layer") else None
        if layout:
            if self.stage:
                assert self.standalone and self.packed and plan["release_row_control"]
            else:
                from ffn_dw_live import Bank
                self.bank=Bank(w,layout)
                self.proof["packing"]=self.bank.proof
            if self.packed:
                check=plan["decode_checked"]["compact"]
                assert check["mode"]==self.packed and check["checks"]==[0]*4 and check["chain_mismatch"]==0
                self.proof["shared_dw"]=check["sha256"]
        self.selected=0
        if self.pairs>1:
            assert self.pairs==4 and not self.reverse and not self.standalone
            self.proof.update(capture_slots=[0,1,3,2,4,5,7,6],pairs=self.pairs)
        if self.standalone:
            assert self.mode!="duplicate" and not self.reverse
            self.selected=1
            self.proof.update(capture_slots=[1],standalone=True)
        if self.mode!="duplicate":
            self.prepare(plan["decode_checked"])
        self.choice=None
        if plan.get("device_crossover"):
            from ffn_mode import Choice
            assert self.product and self.mode=="rgt" and self.packed==164 and self.pairs==1
            assert not (self.reverse or self.standalone or self.mirror or plan.get("value_audit"))
            self.choice=Choice(self.head,self.last)
            assert self.choice.libs==plan["device_crossover"]["libraries"]
            self.head,self.last=self.choice.head,self.choice.tail
            self.proof.update(diagnostic=True,meaning="Slot 1 uses one pair of device-selected kernels for both policies")
        self.observer=None
        if plan.get("value_audit"):
            from ffn_witness import Observer
            assert self.product and self.packed==164 and self.mode=="rgt"
            assert not (self.mirror or self.reverse or self.standalone) and self.pairs==1
            self.observer=Observer(plan)

    def prepare(self,reference):
        from ffn_dec_pair import build
        from ffn_router import launch
        import rank_live
        import tail_live
        w=self.w
        self.rank=rank_live
        self.tail=tail_live
        self.router=launch
        assert reference["bus"]==w._projections.bus
        assert reference["baseline"]==dict(wave_mv=w._projections.sha, down_tail=w._tail.sha)
        assert reference["routers"]["s296"]==w._router_norm.compiled
        (_,_,self.head,self.last),libs=build()
        assert libs==reference["libraries"]
        if self.product:
            from ffn_product_link import load_candidate,load_prior
            assert self.mode=="rgt" and reference["compact"]["mode"]==self.packed
            if self.mirror:
                self.prior_head=load_prior(self.mirror,"ffn_rank",self.head)
                self.prior_tail=load_prior(self.mirror,"ffn_tail",self.last)
            self.head=load_candidate(reference["compact"],self.head)
        # Compile the candidate outside the capture on the same pointer
        # alignment class. Every real invocation rechecks the full fingerprint.
        if "r" in self.mode:
            x=torch.zeros((1,2048),device="cuda",dtype=torch.bfloat16)
            meta={}
            launch(x,x.clone(),x.view(-1).clone(),x.expand(128,-1).contiguous(),"early_finite",meta)
            assert meta==reference["routers"]["early_finite"]
        self.ref=reference
        self.proof.update(
            decode_validation=reference["sha256"],
            meaning=("Only slot 1 captured. Inherited S296 operator stamps are overridden as listed."
                     if self.standalone else
                     "Inherited dispatch stamps describe slot 0. Slot 1 overrides the listed kernels."),
            overrides={},counts={})
        if self.pairs>1:
            self.proof["meaning"]="Even slots inherit S296. Each odd slot overrides the listed kernels."
        if self.mirror:
            self.proof["meaning"]="Slot 0 S296. Slots 1/4 product, 2/3 original M140 control."

    def alternate(self,call,prior=False):
        if self.mode=="duplicate": return call()
        w=self.w
        ref=self.ref
        n=self.proof["counts"]
        overrides=self.proof["overrides"]
        if prior: assert self.mirror
        head=self.prior_head if prior else self.head
        last=self.prior_tail if prior else self.last
        libs=self.mirror["libraries"] if prior else ref["libraries"]
        packed=64 if prior else self.packed
        product=self.product and not prior
        linked=[]
        old_gate=self.rank.fused
        old_tail=self.tail.launch
        def new_router(x,res,gamma,weight,form,active,meta):
            assert form==1 and active and torch.cuda.is_current_stream_capturing()
            n["r"]+=1
            return self.router(x,res,gamma,weight,"early_finite",meta)
        def new_gate(fn,mode,x,weight,xs,ws,logits,ids,prob,y):
            assert mode==7 and torch.cuda.is_current_stream_capturing()
            assert fn is w._projections.ranked.joint and y.dtype==torch.bfloat16
            n["g"]+=1
            if product:
                assert not linked and y.shape==(8,1536) and y.is_contiguous()
                linked.append(y.data_ptr())
            return old_gate(head,13 if product else 10,x,weight,xs,ws,logits,ids,prob,y)
        def new_tail(fn,case,mode,tree,check=False):
            assert (mode,tree,check)==(31,2,False) and fn is w._tail.fn
            assert torch.cuda.is_current_stream_capturing()
            n["t"]+=1
            if product:
                assert case[0].shape==(8,1536) and case[0].is_contiguous()
                ptr=linked.pop()
                assert ptr==case[0].data_ptr() and n["g"]==n["t"]
            if self.packed:
                v=self.bank.lookup(case[1],n["t"]-1)
                case=(case[0],v,*case[2:])
            return old_tail(last,case,packed or 18,tree)
        n.update(dict.fromkeys(self.mode,0))
        with ExitStack() as stack:
            if "r" in self.mode:
                attr=ref["routers"]["early_finite"]
                stack.enter_context(patch.object(w._router_norm,"compiled",attr))
                stack.enter_context(patch.object(decode_bridge,"one",new_router))
                overrides["norm_router"]=dict(symbol="_route_norm_m28",binary=attr)
            if "g" in self.mode:
                stack.enter_context(patch.object(self.rank,"fused",new_gate))
                if product:
                    from ffn_product_link import gate_record
                    overrides["gate"]=gate_record(ref["compact"])
                else:
                    overrides["gate"]=dict(symbol="selected_mv",layout=87,kernel_mode=10,
                                           library=libs["ffn_rank"])
            if "t" in self.mode:
                stack.enter_context(patch.object(self.tail,"launch",new_tail))
                overrides["tail"]=dict(symbol="tail16",mode=packed or 18,tree=2,library=libs["ffn_tail"])
            if self.choice is not None:
                assert product
                overrides["gate"]=dict(symbol="controlled_gate",modes=[10,13],
                                       library=self.choice.libs["ffn_modegate"])
                overrides["tail"]=dict(symbol="controlled_tail",modes=[64,164],tree=2,
                                       library=self.choice.libs["ffn_modetail"])
            out=call()
        assert not linked and n==dict.fromkeys(self.mode,48),n
        if product: self.proof["product_links"]=n["t"]
        return out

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
        if self.observer is not None:
            # Run after alternate installs the actual candidate hooks.
            call=self.observer.wrap(self,call)
        if self.stage:
            from ffn_dw_live import StreamBank
            self.bank=StreamBank(self.w,self.stage)
            self.proof["packing"]=self.bank.proof
        slots=_counters(self.w)
        empty=copy.deepcopy(_state(slots))
        assert not any(empty.values()),_public(empty)
        init=f.moe_layer_index
        base=self.alternate(call) if self.reverse or self.standalone else call()
        self.tables.append(box.concrete_cudagraph_entries)
        after=f.moe_layer_index
        baseline=_state(slots)
        assert baseline["rank.count"]==baseline["tail.calls"]==baseline["pages.count"]==48
        assert baseline["panel.captures"]==self.w._projections.panels.owners
        assert len(baseline["panel.captures"])==48
        assert not shared._NORM_CODES
        if self.standalone:
            self.tables.insert(0,None)
            self.graphs=[None,self.tables[1][self.key].cudagraph]
            self.proof.update(counters=_public(baseline),after_moe_index=after,distinct_pool=False,
                              extra_reserved=0,extra_capture_seconds=0.)
            self.proof["id"]=signature(self.proof)
            self.check()
            print("FFN standalone capture",self.mode,self.proof["id"],flush=True)
            return base
        if self.pairs>1 or self.mirror:
            return self.replicate(box,f,call,slots,empty,init,base,after,baseline)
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
            second=call() if self.reverse else self.alternate(call)
            self.tables.append(box.concrete_cudagraph_entries)
            assert type(second) is type(base)
            assert f.moe_layer_index==after and not shared._NORM_CODES
            observed=_state(slots)
            diffs={k:(v,observed[k]) for k,v in baseline.items() if v!=observed[k]}
            assert not diffs,sorted(diffs)
            self.proof.update(counters=_public(baseline),second_counters=_public(observed),
                              after_moe_index=after,distinct_pool=True,
                              extra_reserved=torch.cuda.memory_reserved()-before,
                              extra_capture_seconds=time.perf_counter()-begin)
        finally:
            _bind(slots,baseline)
            f.moe_layer_index=after
            if self.reverse:
                self.tables.reverse()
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
        # The wrapper expects the returned tensors to match the selected
        # entry. Slot zero always holds S296, even on reversed captures.
        return second if self.reverse else base

    def replicate(self,box,f,call,slots,empty,init,base,after,baseline):
        """Measure address/capture dependence. Each capture owns its tensors."""
        oldpool=box.graph_pool
        order=self.proof["capture_slots"]
        self.pools=[oldpool]
        proofs=[]
        self.tables.extend([None]*(len(order)-1))
        before=torch.cuda.memory_reserved()
        start=time.perf_counter()
        try:
            for i in order[1:]:
                _bind(slots,copy.deepcopy(empty))
                f.moe_layer_index=init
                pool=torch.cuda.graph_pool_handle()
                assert pool not in self.pools and self.tables[i] is None
                self.pools.append(pool)
                box.concrete_cudagraph_entries={}
                box.graph_pool=pool
                if self.mirror:
                    out=self.alternate(call,prior=i in (2,3))
                else:
                    out=self.alternate(call) if i%2 else call()
                assert type(out) is type(base)
                assert f.moe_layer_index==after and not shared._NORM_CODES
                assert _state(slots)==baseline
                self.tables[i]=box.concrete_cudagraph_entries
                proof=dict(slot=i,counters=_public(_state(slots)))
                if (i%2 or self.mirror) and self.mode!="duplicate":
                    proof.update(counts=dict(self.proof["counts"]),
                                 overrides=copy.deepcopy(self.proof["overrides"]))
                if self.mirror:
                    proof["product_links"]=0 if i in (2,3) else self.proof["product_links"]
                proofs.append(proof)
                del out
            if self.mirror:
                # Report the verified candidate endpoint, independent of which
                # of the two versions happened to be captured last.
                per={item["slot"]:item for item in proofs}
                assert per[1]["overrides"]==per[4]["overrides"]
                assert per[2]["overrides"]==per[3]["overrides"]
                assert per[1]["product_links"]==per[4]["product_links"]==48
                self.proof["overrides"]=copy.deepcopy(per[1]["overrides"])
        finally:
            _bind(slots,baseline)
            f.moe_layer_index=after
            box.concrete_cudagraph_entries=self.tables[0]
            box.graph_pool=oldpool
            if oldpool is not None:
                from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
                set_graph_pool_id(oldpool)
        self.graphs=[t[self.key].cudagraph for t in self.tables]
        assert all(g is not None for g in self.graphs)
        assert len({id(g) for g in self.graphs})==len(order)
        assert all(t[self.key].input_addresses==self.tables[0][self.key].input_addresses for t in self.tables)
        self.proof.update(counters=_public(baseline),replicas=proofs,after_moe_index=after,distinct_pool=True,
                          extra_reserved=torch.cuda.memory_reserved()-before,
                          extra_capture_seconds=time.perf_counter()-start)
        self.proof["id"]=signature(self.proof)
        print("FFN replicated capture",self.mode,self.proof["id"],self.proof["extra_reserved"],flush=True)
        return base

    def check(self):
        table=self.box.concrete_cudagraph_entries
        assert table is self.tables[self.selected] and len(table)==1
        assert table[self.key].cudagraph is self.graphs[self.selected]
        assert self.graphs[self.selected] is not None
        return dict(slot=self.selected,mode=self.mode,proof=self.proof["id"])

    def select(self,index):
        assert index in range(len(self.tables)) and not self.w._bw1000_active and not shared._COUNT_CAPTURE
        if self.standalone: assert index==1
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
