"""D255. Shadow the real post-attention residual and 128-expert router.

Only active on a diagnostic graph. Preserve every original model tensor and
compare to all newly produced values on each replay. Nothing is injected into
rank selection. Host inspection happens after the final step.
"""
import torch
from mv_live import PageWorker as Parent, PageAudit as ParentAudit
from backends.hygon_bw1000.graph_gemv import shared
from norm_router import one


class Check:
    def __init__(self, model):
        self.layers=[m for m in model.modules() if hasattr(m,"post_attention_layernorm")
                     and hasattr(getattr(m,"mlp",None),"gate")]
        print("post-norm gate layers",len(self.layers),flush=True)
        assert len(self.layers)==48
        self.next=None
        self.pos=torch.zeros(1,device="cuda",dtype=torch.int64)
        self.seen=torch.zeros_like(self.pos)
        self.buffer=torch.zeros((48*127,2,128),device="cuda",dtype=torch.bfloat16)
        self.mismatch=torch.zeros((48*127,4),device="cuda",dtype=torch.float32)
        self.sequence=[]
        self.compiled={}
        # Trigger the exact signature before capture.
        x=torch.zeros((1,2048),device="cuda",dtype=torch.bfloat16)
        g=torch.ones_like(x[0])
        w=torch.zeros((128,2048),device="cuda",dtype=torch.bfloat16)
        one(x,x.clone(),g,w,1,True,self.compiled)
        for j,m in enumerate(self.layers):
            norm=m.post_attention_layernorm
            gate=m.mlp.gate
            if j==0:
                print("post-norm route",type(norm),type(gate),tuple(gate.weight.shape),gate.weight.dtype,flush=True)
            assert gate.weight.shape==(128,2048) and gate.weight.dtype==torch.bfloat16
            assert gate.weight.is_contiguous() and norm.weight.is_contiguous()
            assert norm.variance_epsilon==1.e-6
            norm.register_forward_hook(self.prepare(j,gate),with_kwargs=True)
            gate.register_forward_hook(self.record(j),with_kwargs=True)

    def active(self):
        return shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()

    def prepare(self,j,gate):
        def hook(norm,args,kwargs,out):
            if not self.active():
                return
            assert self.next is None and len(out)==2
            x=args[0]
            r=args[1] if len(args)>1 else kwargs["residual"]
            assert x.shape==r.shape==(1,2048) and x.is_contiguous() and r.is_contiguous()
            y,u=out
            c,s=shared._NORM_CODES[y.data_ptr()]
            info={}
            pred=one(x,r,norm.weight,gate.weight,1,True,info)
            assert info==self.compiled
            diff=torch.stack([(v!=z).sum().float() for v,z in zip(pred[:4],(y,u,c,s),strict=True)])
            self.next=j,y,diff,pred[-1]
        return hook

    def record(self,j):
        def hook(module,args,kwargs,out):
            if not self.active():
                return
            i,y,diff,pred=self.next
            assert j==i and args[0].data_ptr()==y.data_ptr()
            value=out[0] if isinstance(out,tuple) else out
            assert value.shape==(1,128) and value.dtype==pred.dtype
            self.buffer.index_copy_(0,self.pos,torch.stack((value,pred),1))
            self.mismatch.index_copy_(0,self.pos,diff[None,:])
            self.seen.add_(1)
            self.pos.add_(1).remainder_(len(self.buffer))
            self.next=None
            self.sequence.append(j)
        return hook

    def start(self):
        assert self.sequence==list(range(48)) and self.next is None
        self.seen.zero_()
        self.pos.zero_()

    def result(self, events=False):
        n=48*127
        assert self.seen.item()==n and self.pos.item()==0
        ref,got=self.buffer.float().unbind(1)
        assert torch.isfinite(self.buffer).all()
        def rank(a):
            return torch.argsort(a,dim=1,descending=True,stable=True)[:,:8]
        a,b=rank(ref),rank(got)
        w=ref.gather(1,a).softmax(-1)
        v=got.gather(1,b).softmax(-1)
        def error(x,y):
            return float((x-y).double().norm()/x.double().norm().clamp_min(1.e-20))
        def count(test):
            return int(test.any(1).sum())
        r=((ref-got).norm(dim=1)/ref.norm(dim=1).clamp_min(1.e-20))
        diffs=self.mismatch.sum(0).to(torch.int64).tolist()
        item = dict(rows=n, replays=127, layers=self.sequence, checked=True, binary=self.compiled,
                    changed_outputs=diffs, logits_changed=int((ref!=got).sum()), elements=ref.numel(),
                    any_change=count(ref!=got), rank_order=count(a!=b),
                    selected_logit_changes=count(ref.gather(1,a)!=got.gather(1,b)),
                    membership=count(a.sort(dim=1).values!=b.sort(dim=1).values),
                    weight_changes=count(w!=v), weight_l2=error(w,v), logits_l2=error(ref,got),
                    max_row_l2=float(r.max()), worst_layer=int(r.argmax())%48,
                    changes_by_layer=(ref!=got).sum(1).view(127,48).sum(0).tolist())
        if events:
            # Stable ordering on BF16 logits with lower IDs first on ties,
            # as in the original rank_wave_mv. These weights are the PyTorch
            # comparison, not a dump of the model's normalized probabilities.
            state = torch.stack(((a != b).any(1),
                                 (a.sort(dim=1)[0] != b.sort(dim=1)[0]).any(1),
                                 (ref.gather(1,a) != got.gather(1,b)).any(1),
                                 (w != v).any(1)),dim=1)
            changed = state.any(1).nonzero().flatten()
            item["events"] = torch.cat((changed[:,None],state[changed].long()),dim=1).tolist()
            item["equal_reference_boundary"] = int((ref.sort(dim=1,descending=True).values[:,7:9].diff(dim=1)==0).sum())
        return item


class PageWorker(Parent):
    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        self._router_norm=Check(self.model_runner.model)
        return result


class PageAudit(ParentAudit):
    def begin_native_request(self):
        self._router_norm.start()
        return super().begin_native_request()

    def audit_norm_route(self):
        return self._router_norm.result()

    def inspect_routing_events(self):
        return self._router_norm.result(events=True)
