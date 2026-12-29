"""Private inputs and explicit experiment controls on the vLLM model worker."""
from pathlib import Path
import json
import shutil
import torch

from backends.hygon_bw1000 import graph_routing as routing, prefill_moe as expert
from moe_live import Capture
from moe_next import binary_id
import gate_panel


class Stamp:
    """Observe code objects returned by the actual Triton launches, outside time trials."""
    def __init__(self,module,name):
        self.module,self.name=module,name
        self.old=getattr(module,name)
        self.handle=None
        self.calls=0
        setattr(module,name,self)

    def __getitem__(self,grid):
        def run(*args,**kw):
            k=self.old[grid](*args,**kw)
            if not self.calls: self.handle=k
            assert k is self.handle
            self.calls+=1
            return k
        return run

    def finish(self):
        setattr(self.module,self.name,self.old)
        assert self.calls==192
        return binary_id(self.handle)


class S296Capture(Capture):
    """Tap the resident 16N x 64K panel, not the unpanelled 1119 capture."""
    def __init__(self,worker):
        self.out=Path("moe-input")
        assert not self.out.exists() and shutil.disk_usage(".").free>7*(1<<30)
        self.out.mkdir(mode=0o700)
        self.calls=0
        self.selected={0,48+12,96+24,144+47}
        self.ring=getattr(worker,"_ffn_ring",None)
        assert bool(self.ring)==json.loads(Path("ffn-plan.json").read_bytes())["trace_decode"]
        if self.ring: self.ring.begin()
        self.original=(routing.fused_gate_swiglu,routing.indexed_down,routing._combine_routes)
        assert self.original[0].__self__.panel=="pack4_kn"
        assert self.original[2].cols==256
        self.row=None
        self.records=[]
        self.router={}
        self.residual={}
        self.post={}
        self.trace_post=json.loads(Path("ffn-plan.json").read_bytes()).get("trace_post",False)
        self.counts=[]
        self.hooks=[]
        layers=[l for l in worker.model_runner.model.modules() if hasattr(l,"post_attention_layernorm")
                and hasattr(getattr(l,"mlp",None),"gate")]
        assert len(layers)==48
        for j in sorted(i%48 for i in self.selected):
            self.hooks.append(layers[j].mlp.gate.register_forward_hook(self.watch(j)))
            if self.trace_post:
                self.hooks.append(layers[j].post_attention_layernorm.register_forward_pre_hook(
                    self.save_post(j),with_kwargs=True))
            if j<47:
                self.hooks.append(layers[j].post_attention_layernorm.register_forward_hook(
                    self.save_skip(j,layers[j+1].input_layernorm.weight)))
        self.stamps={"encode":Stamp(gate_panel,"_encode_product"),
                     "down":Stamp(expert,"_down_projection")}

    def save_post(self,j):
        def invoke(mod,args,kwargs):
            if self.calls in self.selected and j==self.calls%48:
                x=args[0]
                residual=args[1] if len(args)>1 else kwargs["residual"]
                assert not self.post and mod.variance_epsilon==1.e-6
                assert x.shape==residual.shape==(8192,2048)
                assert x.dtype==residual.dtype==mod.weight.dtype==torch.bfloat16
                self.post=dict(post_x=x.detach().clone(),post_res=residual.detach().clone(),
                               post_gamma=mod.weight.detach().clone())
        return invoke

    def save_skip(self,j,weight):
        def invoke(mod,args,out):
            if self.calls in self.selected and j==self.calls%48:
                assert not self.residual and out[1].shape==(8192,2048)
                self.residual=dict(skip=out[1].detach().clone(),next_gamma=weight.detach())
        return invoke

    def watch(self,j):
        def invoke(mod,args,out):
            if self.calls in self.selected and j==self.calls%48:
                y=out[0] if isinstance(out,tuple) else out
                assert y.shape==(8192,128) and not self.router
                self.router=dict(gate_input=args[0].detach().clone(),logits=y.detach().clone(),
                                 router_w=mod.weight.detach())
        return invoke

    def gate(self,x,w,xs,ws,counts,**kw):
        assert w._panel_arm=="p16n"
        result=super().gate(x,w,xs,ws,counts,**kw)
        self.counts.append(counts.detach().clone())
        if self.row is not None:
            assert "logits" in self.router
            self.row.update(self.router)
            self.row.update(self.residual)
            if self.trace_post:
                assert len(self.post)==3
                self.row.update(self.post)
                self.post={}
            self.residual={}
            self.router={}
        return result

    def finish(self):
        for h in self.hooks: h.remove()
        records=super().finish()
        assert len(self.counts)==192 and not self.router and not self.post
        counts=torch.stack(self.counts).cpu()
        assert counts.shape==(192,128) and (counts.sum(1)==65536).all()
        torch.save(counts,self.out/"counts.pt")
        return dict(records=records,shape=list(counts.shape),panel=[16,64],post=self.trace_post,
                    decode=self.ring.save(self.out) if self.ring else None,
                    stamps={key:k.finish() for key,k in self.stamps.items()})


_ACTIVE=None


def control(worker,what,arm="s296"):
    global _ACTIVE
    if what=="finish":
        assert _ACTIVE is not None
        obj,_ACTIVE=_ACTIVE,None
        return obj.finish()
    assert _ACTIVE is None
    if what=="capture":
        _ACTIVE=S296Capture(worker)
    else:
        assert what in ("select","verify")
        from ffn_candidate import Live
        _ACTIVE=Live(worker,arm,verify=what=="verify")
    _ACTIVE.install()
    return True
