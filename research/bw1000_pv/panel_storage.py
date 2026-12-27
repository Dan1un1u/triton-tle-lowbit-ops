"""Single-copy expert panels inside an isolated vLLM worker.

The conversion happens only at model load. Graph inputs and model buffers
keep their original addresses. Never write through to a checkpoint file.
"""
import torch
import gate_panel as ops


class Panels:
    @torch.no_grad()
    def __init__(self, model, mode, paired):
        self.arm=ops.MV_MODE[mode]
        self.spec=ops.LAYOUTS[self.arm]
        self.armed=False
        self.owners=set()
        self.captures=set()
        weights=[module.w13_weight for _,module in model.named_modules()
                 if getattr(module,"w13_weight",None) is not None]
        assert len(weights)==48 and all(w.is_cuda and getattr(w,"_bw1000_paired_columns",False)
                                        and not hasattr(w,"_panel_arm") for w in weights)
        for w in weights:
            ptr=w.data_ptr()
            assert ptr not in self.owners
            packed=ops.weight(w,self.spec)
            assert torch.equal(ops.original(packed,self.spec),w)
            w.copy_(packed)
            del packed
            assert w.data_ptr()==ptr
            w._panel_arm=self.arm
            self.owners.add(ptr)
        self.resident=sum(w.numel()*w.element_size() for w in weights)
        # Model sizing and warmup can still invoke old non-graph paths.
        # Conversion back is strictly forbidden after the expert RPC.
        old=paired._logical_weights
        def logical(w,ws):
            if getattr(w,"_panel_arm",None):
                w=self.warm_only(w)
            return old(w,ws)

        old_gate=paired.graph_routing.fused_gate_swiglu
        def initial_gate(x,w,*a,**kw):
            if getattr(w,"_panel_arm",None):
                w=self.warm_only(w)
            return old_gate(x,w,*a,**kw)

        paired._logical_weights=logical
        paired.graph_routing.fused_gate_swiglu=initial_gate

    def warm_only(self,w):
        assert not self.armed and w._panel_arm==self.arm
        original=ops.original(w,self.spec)
        original._bw1000_paired_columns=True
        return original

    def check(self, w, active):
        assert w._panel_arm==self.arm
        if active:
            assert w.data_ptr() in self.owners and w.data_ptr() not in self.captures
            self.captures.add(w.data_ptr())

    def description(self):
        assert self.captures==self.owners and len(self.owners)==48
        return dict(arm=self.arm,panel=list(self.spec),resident_bytes=self.resident,
                    inverse_exact=len(self.owners),captures=len(self.captures))

    def shadow(self,old,x,w,xs,ws,kw):
        # Inverse transform the eight *selected* experts for the diagnostic
        # control only. The timed graph has no selector or inverse transform.
        ids=kw["expert_ids"]
        n,k=self.spec
        indices=ids.to(torch.long)
        small=w.index_select(0,indices)
        raw=small.view(8,1536//n,2048//k,n,k).transpose(2,3).contiguous().view_as(small)
        scale=ws.view(128,1536).index_select(0,indices)
        local=torch.arange(8,dtype=ids.dtype,device=ids.device)
        return old(x,raw,xs,scale,**{**kw,"expert_ids":local})
