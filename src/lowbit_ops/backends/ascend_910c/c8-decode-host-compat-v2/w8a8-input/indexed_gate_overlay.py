"""Use the routed expert IDs in the fixed graph and audit actual decode tensors."""
import os

import torch
import torch_npu

from decode_gate_up import EXPERTS, GATE_UP, INPUT, ROWS, cann_dot, epilogue
from gate_native_cube_runner import NativeCube


ENABLED = os.environ.get("FLAGOS_DECODE_GATE_INDEXED") == "1"
BN, BK = 256, 512
SAMPLES = (1, 3, 48)


class IndexedGate:
    def __init__(self, worker):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        self.worker = worker
        self.ctx = _EXTRA_CTX
        self.weights = {}
        self.native = None
        self.captured = 0
        self.samples = []
        self.audit_calls = 0
        self.original_dispatch = None

    def start_verification(self):
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context
        from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

        assert self.captured == 48 and len(self.weights) == 48
        assert self.original_dispatch is None and not self.samples
        original = ACLGraphWrapper.__call__
        self.original_dispatch = original

        def audit_decode(wrapper, *args, **kwargs):
            context = get_forward_context()
            if context.cudagraph_runtime_mode != CUDAGraphMode.FULL or self.audit_calls >= 48:
                return original(wrapper, *args, **kwargs)
            assert self.audit_calls == 0
            prior = context.cudagraph_runtime_mode
            context.cudagraph_runtime_mode = CUDAGraphMode.NONE
            try:
                return original(wrapper, *args, **kwargs)
            finally:
                context.cudagraph_runtime_mode = prior

        ACLGraphWrapper.__call__ = audit_decode
        return dict(rank=self.worker.rank, captured_calls=self.captured)

    def run(self, x, w, prefix, row_scale, channels, ids):
        assert ids.shape == (ROWS,) and ids.dtype == torch.int32 and ids.is_contiguous()
        if self.native is None:
            assert not getattr(self.ctx, "capturing", False)
            self.native = NativeCube("/native-gate")
        self.weights[w.data_ptr()] = w
        raw = self.native("pipe", x, w, ids)
        code, scale = epilogue(raw, prefix, row_scale, channels)
        if getattr(self.ctx, "capturing", False):
            self.captured += 1
        elif self.original_dispatch is not None and self.audit_calls < 48:
            self.audit_calls += 1
            if self.audit_calls in SAMPLES:
                self.samples.append((self.audit_calls, x.clone(), prefix.clone(), row_scale.clone(), channels,
                                     ids.clone(), w, raw.clone(), code.clone(), scale.clone()))
        return code, scale, raw

    def verify(self):
        assert self.captured == 48 and len(self.weights) == 48, (self.worker.rank,self.captured,len(self.weights))
        from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

        assert self.original_dispatch is not None
        ACLGraphWrapper.__call__ = self.original_dispatch
        self.original_dispatch = None
        assert self.audit_calls == 48 and tuple(row[0] for row in self.samples) == SAMPLES, (
            self.worker.rank, self.audit_calls, [row[0] for row in self.samples])
        checks = []
        for ordinal,x,prefix,row_scale,channels,ids,weight,raw,code,scale in self.samples:
            expected_ids = torch.searchsorted(prefix.cpu(), torch.arange(ROWS,dtype=torch.int64), right=True)
            assert torch.equal(ids.cpu().long(), expected_ids)
            selection = ids.long()
            weights = torch_npu.npu_format_cast(weight, 2).index_select(0, selection).cpu()
            activations = x.cpu()
            assert activations.count_nonzero().item(), (self.worker.rank, ordinal, ids.cpu().tolist())
            want = torch.stack([activations[i].int() @ weights[i].int() for i in range(ROWS)])
            assert torch.equal(want, raw.cpu())
            channel = channels.index_select(0, selection).cpu()
            gates, up = (want.float() * row_scale.cpu()[:,None] * channel).chunk(2,dim=1)
            y = torch.nn.functional.silu(gates) * up
            s = y.abs().amax(dim=1) / 127
            q = (y / torch.where(s==0,1,s)[:,None]).round().clamp(-127,127).to(torch.int8)
            ref = (q.float()*s[:,None])
            actual = code.cpu().float()*scale.cpu()[:,None]
            error = ((actual - ref).norm()/ref.norm().clamp_min(1e-12)).item()
            assert error < 0.01, (ordinal,error)
            checks.append(dict(graph_layer_call=ordinal, sorted_experts_exact=True,
                               raw_int32_exact=True,same_precision_l2=error))
        return dict(rank=self.worker.rank, captured_calls=self.captured, checks=checks,
                    audit_calls=self.audit_calls, reference="first real decode step of separate request",
                    additional_weight_bytes=0, binary_sha256="e57fb9429d6ae4edf5fe82008b98a8ab250cfd18a6d3e689d7e663f1ae2a4b54")

