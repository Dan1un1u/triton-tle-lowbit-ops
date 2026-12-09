"""Route the captured single-token down projection through the verified NZ Cube kernel."""

from hashlib import sha256

import torch
import torch_npu

from native_down_launcher import NativeDown


PIN = "ff2481128f48758f0971d8520caac8a53474885ccd4e052f86914a17c7f3f854"


class NativeDownOverlay:
    def __init__(self, worker):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        self.worker = worker
        self.context = _EXTRA_CTX
        self.enabled = False
        self.captured = 0
        self.audit_calls = 0
        self.samples = []
        self.native = NativeDown("/native-down/down_native_cube.o")
        assert sha256(self.native.binary).hexdigest()==PIN

    def project(self, x, weight):
        ids = self.worker._indexed_sorted_experts
        assert ids is not None and ids.shape==(8,) and ids.dtype==torch.int32
        assert torch_npu.get_npu_format(weight)==29
        raw=self.native.raw(512,x,weight,ids)
        if getattr(self.context,"capturing",False) or torch.npu.is_current_stream_capturing():
            self.captured+=1
        return raw

    def observe(self,x,weight,raw,order,row_scale,scale,probabilities,output):
        gate = self.worker._indexed_gate
        if gate.original_dispatch is None or self.audit_calls>=48 or gate.audit_calls==0:
            return
        self.audit_calls+=1
        if self.audit_calls in (1,24,48):
            self.samples.append((self.audit_calls, x.clone(),weight,raw.clone(),order.clone(),
                                 row_scale.clone(),scale,probabilities.clone(),output.clone(),
                                 self.worker._indexed_sorted_experts.clone()))

    def verify(self):
        assert self.captured==self.audit_calls==48
        reports=[]
        for label,x,w,raw,order,rs,scale,p,y,ids in self.samples:
            index=ids.long()
            available = torch_npu.npu_format_cast(w,2).index_select(0,index).cpu()
            activations=x.cpu().int()
            actual=raw.cpu()
            ref=torch.stack([activations[i] @ available[i].int() for i in range(8)])
            assert torch.equal(actual,ref), (self.worker.rank,label)
            scales=scale.index_select(0,index).cpu().float()
            projected=(ref.float()*rs.cpu()[:,None]*scales).bfloat16()
            expected=(projected[order.cpu().abs().long()].float()*p.cpu().float().flatten()[:,None]).sum(0)
            expected=expected.view(1,-1).bfloat16().float()
            got=y.cpu().float()
            error=float((got-expected).norm()/expected.norm().clamp_min(1e-12))
            assert error<.01,(self.worker.rank,label,error)
            reports.append(dict(layer_call=label,int32_exact=True,relative_l2=error))
        assert [r["layer_call"] for r in reports]==[1,24,48]
        return dict(rank=self.worker.rank,captured=self.captured,checked_calls=self.audit_calls,binary_sha256=PIN,checks=reports)
