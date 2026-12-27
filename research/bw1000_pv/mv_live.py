"""Replace only graph-captured batch-one projections backed by real operator tests.

In a diagnostic capture compare every selected launch against the original and
return the original. Timed captures never issue the diagnostic launches.
"""
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path

import torch

from backends.hygon_bw1000 import graph_gemv as gemv
import bw1000_paired_gate_worker as paired
from mv_device import launch,load
from pv_worker import Audit as ModelAudit
from route_live import Worker as RouteWorker
from page_live import Worker as WithPages, Audit as WithPageAudit


@dataclass(frozen=True)
class DeferredRow:
    """A raw BF16 row and a sentinel. Only the fused O projection may consume it."""
    codes: torch.Tensor
    scales: None = None


class Projections:
    def __init__(self,model):
        plan=json.loads(Path("mv-plan.json").read_bytes())
        tested=json.loads(Path("mv-op.json").read_bytes())
        self.library,self.sha=load()
        self.bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"])
        assert self.sha==tested["library"] and self.bus==tested["bus"] and tested["complete"]
        self.modes=plan["modes"]
        self.shadow=plan["shadow"]
        self.hits=Counter()
        self.pending=None
        assert self.modes and set(self.modes)<={"o","gate"}
        from panel_contract import MV_MODE, LAYOUTS
        self.panels=None
        for which,mode in self.modes.items():
            assert (10<=mode<40)==(which=="o") and mode>0
            if mode>=40:
                from panel_storage import Panels
                name=MV_MODE[mode]
                assert tested["gate_layouts"][str(mode)]==dict(name=name,panel=list(LAYOUTS[name]))
                self.panels=Panels(model,mode,paired)
            group=tested["tests"]["o_full" if which=="o" else which]
            assert not any(group["check"][str(mode)]["changed"])
        self.steps=127*48
        if self.shadow:
            self.seen=torch.zeros(1,dtype=torch.long,device="cuda")
            self.index=torch.zeros_like(self.seen)
            self.log=torch.empty((len(self.modes)*self.steps,3),device="cuda")
            self.order=[]
        else:
            proof=json.loads(Path("mv-checked.json").read_bytes())
            assert proof["verified"] and proof["shadow"] and proof["bus"]==self.bus
            assert proof["library"]==self.sha and proof["steps"]==self.steps
            assert self.modes.items()<=proof["modes"].items()
        from panel_contract import RANK_MODES
        self.ranked=None
        if self.modes.get("gate") in RANK_MODES:
            from rank_live import Ranked
            mode=self.modes["gate"]
            assert tested["rank"]["actual_logits"] and tested["rank"]["modes"][str(mode)]["experts_exact"]
            if not self.shadow:
                assert proof["ranking"]["verified"] and proof["ranking"]["mode"]==mode
            self.ranked=Ranked(mode,self.sha,self.shadow)
        self.install()

    def check(self,which,y,z):
        assert y.shape==z.shape and y.dtype==z.dtype==torch.bfloat16
        self.order.append(which)
        delta=y.float()-z.float()
        item=torch.stack((delta.square().sum(),z.float().square().sum(),(y!=z).sum().float()))
        self.log.index_copy_(0,self.index,item.view(1,3))
        self.seen.add_(1)
        self.index.add_(1).remainder_(self.log.shape[0])

    @staticmethod
    def active():
        return gemv.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()

    def install(self):
        if "gate" in self.modes:
            old=paired.packed_decode_gemv
            def gate(x,w,xs,ws,**kw):
                active=self.active()
                if w.shape!=(128,1536,2048) or (not active and self.panels is None):
                    return old(x,w,xs,ws,**kw)
                if self.panels:
                    self.panels.check(w,active)
                assert kw["paired_gate_columns"]==128 and kw["output_dtype"]==torch.bfloat16
                y=torch.empty((8,1536),dtype=kw["output_dtype"],device=x.device)
                if active and self.ranked is not None:
                    self.ranked.consume(x,w,xs,ws,kw["expert_ids"],y)
                else:
                    mode=53 if self.ranked is not None else self.modes["gate"]
                    launch(self.library,mode,x,w,xs,ws,kw["expert_ids"],y)
                if not active:
                    return y
                self.hits["gate"]+=1
                if self.shadow:
                    z=(self.panels.shadow(old,x,w,xs,ws,kw) if self.panels
                       else old(x,w,xs,ws,**kw))
                    self.check("gate",y,z)
                    return z
                return y
            paired.packed_decode_gemv=gate
        if "o" in self.modes:
            pipeline=gemv.pipeline
            quant=pipeline.encode_o_projection
            dense=pipeline._scaled_int8_gemm
            def encode(x,**kw):
                if not self.active() or x.shape!=(1,4096):
                    return quant(x,**kw)
                assert self.pending is None and x.dtype==torch.bfloat16
                self.pending=x
                return quant(x,**kw) if self.shadow else DeferredRow(x)
            def projection(x,w,xs,ws,*,output_dtype,out=None):
                if not self.active() or w.shape!=(2048,4096):
                    assert xs is not None
                    return dense(x,w,xs,ws,output_dtype=output_dtype,out=out)
                raw,self.pending=self.pending,None
                assert raw is not None and output_dtype==torch.bfloat16
                assert self.shadow or (xs is None and x is raw)
                y=out if out is not None and not self.shadow else torch.empty(
                    (1,2048),device=x.device,dtype=output_dtype)
                launch(self.library,self.modes["o"],raw,w,None,ws,None,y)
                self.hits["o"]+=1
                if self.shadow:
                    z=dense(x,w,xs,ws,output_dtype=output_dtype,out=out)
                    self.check("o",y,z)
                    return z
                gemv._count("o_gemv")
                return y
            pipeline.encode_o_projection=encode
            pipeline._scaled_int8_gemm=projection

    def report(self):
        assert self.pending is None and self.hits==dict.fromkeys(self.modes,48),dict(self.hits)
        return dict(bus=self.bus,library=self.sha,modes=self.modes,shadow=self.shadow,
                    captured=dict(self.hits),
                    **(dict(storage=self.panels.description()) if self.panels else {}))

    def validate(self):
        assert self.shadow and self.seen.item()==self.log.size(0) and self.index.item()==0
        order=sorted(self.modes,key=lambda name:(name=="gate",name))
        assert self.order==order*48
        capture=self.report()
        capture.update(steps=self.steps,verified=True,tests={})
        for idx,k in enumerate(order):
            vals=self.log[idx::len(order)]
            err2,norm2,mismatch=vals.T
            rel=(err2/norm2.clamp_min(1e-20)).sqrt()
            assert len(rel)==self.steps
            capture["tests"][k]=dict(changed=int(mismatch.sum()),bad_rows=int((mismatch!=0).sum()),
                 elements=self.steps*(12288 if k=="gate" else 2048),max_l2=float(rel.max()),
                 l2=float((err2.double().sum()/norm2.double().sum().clamp_min(1e-30)).sqrt()))
            capture["verified"] &= (torch.isfinite(rel).all().item() and int(mismatch.sum())==0)
        if self.ranked is not None:
            capture["ranking"]=self.ranked.verify()
        return capture


class Provider:
    def load_model(self,*args,**kwargs):
        value=super().load_model(*args,**kwargs)
        self._projections=Projections(self.model_runner.model)
        if self._projections.ranked is not None:
            assert self._wave_route.mode=="key"
            self._wave_route.ranked=self._projections.ranked
        return value


class Worker(Provider,RouteWorker):
    pass


class PageWorker(Provider,WithPages):
    pass


class Evidence:
    def select_experts(self, names):
        panels=self._projections.panels
        if panels is not None:
            from panel_contract import storage, panel_chain
            assert panel_chain(names) and storage(names[0])==panels.arm
            panels.armed=True
        return super().select_experts(names)

    def portable_capture(self):
        report=super().portable_capture()
        report["projection_capture"]=self._projections.report()
        return report

    def begin_native_request(self):
        obj=self._projections
        if obj.ranked is not None:
            obj.ranked.begin()
        if obj.shadow:
            obj.seen.zero_()
            obj.index.zero_()
        return super().begin_native_request()

    def finish_native_request(self):
        report=super().finish_native_request()
        report["decode_mv"]=self._projections.report()
        return report

    def projection_audit(self):
        return self._projections.validate()


class Audit(Evidence,ModelAudit):
    pass


class PageAudit(Evidence,WithPageAudit):
    pass
