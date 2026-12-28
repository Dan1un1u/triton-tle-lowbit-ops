"""Compose separately verified Decode epilogues only at graph capture.
The original fused Gate/Up and page readers remain in the chain.
No model activation is cached between requests.
"""
import json
from pathlib import Path

import torch

from mv_live import PageWorker as Parent, PageAudit as ParentAudit
from norm_live import Check
from norm_router import one
from backends.hygon_bw1000.graph_gemv import shared


class DirectRouter:
    """Normalize the post-Attention sum and produce router logits together."""
    def __init__(self,model):
        layers=[m for m in model.modules() if hasattr(m,"post_attention_layernorm")
                and hasattr(getattr(m,"mlp",None),"gate")]
        assert len(layers)==48
        self.next=None
        self.sequence=[]
        self.compiled={}
        x=torch.zeros((1,2048),dtype=torch.bfloat16,device="cuda")
        one(x,x.clone(),layers[0].post_attention_layernorm.weight,
            layers[0].mlp.gate.weight,1,True,self.compiled)
        for j,m in enumerate(layers):
            norm,gate=m.post_attention_layernorm,m.mlp.gate
            assert norm._flagos_w8a8_output and norm.variance_epsilon==1.e-6
            assert norm.weight.shape==(2048,) and gate.weight.shape==(128,2048)
            assert all(v.dtype==torch.bfloat16 and v.is_contiguous() for v in (norm.weight,gate.weight))
            assert gate.bias is None
            norm.forward=self.entry(j,norm,gate,norm.forward)
            gate.forward=self.exit(j,gate,gate.forward)

    @staticmethod
    def active():
        return shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()

    def entry(self,j,norm,gate,old):
        def run(x,residual=None):
            if not self.active():
                return old(x,residual)
            assert self.next is None and j==len(self.sequence)
            assert x.shape==residual.shape==(1,2048) and x.is_contiguous() and residual.is_contiguous()
            assert x.dtype==residual.dtype==torch.bfloat16
            meta={}
            y,u,c,s,logits=one(x,residual,norm.weight,gate.weight,1,True,meta)
            assert meta==self.compiled and y.data_ptr() not in shared._NORM_CODES
            shared._NORM_CODES[y.data_ptr()]=(c,s)
            shared._count("rmsnorm_int8",1)
            self.next=j,y,logits
            return y,u
        return run

    def exit(self,j,gate,old):
        def run(value,*args,**kwargs):
            if not self.active():
                return old(value,*args,**kwargs)
            assert not args and not kwargs
            index,y,logits=self.next
            assert j==index and y.data_ptr()==value.data_ptr()
            self.next=None
            self.sequence.append(j)
            return (logits,None) if gate.return_bias else logits
        return run

    def start(self):
        assert self.next is None and self.sequence==list(range(48))


class PageWorker(Parent):
    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        plan=json.loads(Path("epilogue-plan.json").read_bytes())
        model=self.model_runner.model
        self._router_norm=None
        self._hidden=None
        self._tail=None
        if "tail" in plan:
            from tail_live import DirectTail
            self._tail=DirectTail(self._projections.shadow)
        if "router" in plan:
            self._router_norm=(Check if self._projections.shadow else DirectRouter)(model)
        if "hidden" in plan:
            from hidden_live import Bridge
            self._hidden=Bridge(model,self._projections.shadow)
        if Path("/work/o-direct-plan").is_file():
            self._joint_producer.o_rows.attach(model)
        return result


class PageAudit(ParentAudit):
    def begin_native_request(self):
        if self._router_norm is not None:
            self._router_norm.start()
        if self._hidden is not None:
            self._hidden.begin()
        if self._tail is not None:
            self._tail.start()
        return super().begin_native_request()

    def finish_native_request(self):
        rec=super().finish_native_request()
        if self._router_norm is not None:
            rec["norm_router"]=dict(shadow=self._projections.shadow,
                                    layers=self._router_norm.sequence,
                                    binary=self._router_norm.compiled)
        if self._hidden is not None:
            rec["hidden_qkv"]=self._hidden.summary()
        if self._tail is not None:
            rec["wave_tail"]=self._tail.stamp()
        return rec

    def audit_wave_tail(self):
        return self._tail.proof()

    def audit_norm_route(self):
        return self._router_norm.result()

    def audit_hidden_qkv(self):
        return self._hidden.proof()
