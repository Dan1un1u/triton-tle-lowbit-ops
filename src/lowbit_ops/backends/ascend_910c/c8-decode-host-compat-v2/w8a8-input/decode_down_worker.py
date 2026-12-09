"""Apply the measured 8-row down projection and route tail in the decode graph."""
from contextvars import ContextVar
from dataclasses import dataclass
import os

import torch

from decode_down import EXPERTS, K, N, SLOTS, project, tail
from decode_gate_worker import GateUpDecodeWorker
from runtime_overlay import singleton


@dataclass
class DecodeCall:
    metadata: object = None
    expert_ids: torch.Tensor | None = None
    output: torch.Tensor | None = None


class DownMoveWorker(GateUpDecodeWorker):
    def load_model(self):
        super().load_model()
        self._down_enabled = os.environ["FLAGOS_DOWN_MODE"] == "route_ids256"
        self._down_calls = 0
        self._down_rejections = []
        if self._down_enabled:
            self._warm_tail()
            self._install_down()

    def _warm_tail(self):
        device = self.device
        raw = torch.zeros((SLOTS, N), device=device, dtype=torch.int32)
        prefix = torch.arange(1, EXPERTS + 1, dtype=torch.int64, device=device).clamp_max(SLOTS)
        rows = torch.arange(SLOTS, device=device, dtype=torch.int32)
        row_scale = torch.ones((SLOTS,), device=device, dtype=torch.float32)
        channels = torch.ones((EXPERTS, N), device=device, dtype=torch.bfloat16)
        probs = torch.full((1, SLOTS), 1 / SLOTS, device=device, dtype=torch.bfloat16)
        for dtype in (torch.int32, torch.int64):
            output = tail(raw, prefix, rows, row_scale, channels, probs, raw=True,
                          expert_ids=rows.to(dtype), tile=256)
            assert output.count_nonzero().item() == 0

    def _install_down(self):
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
        from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
        from vllm_ascend.quantization.quant_type import QuantType

        active = ContextVar("flagos_down_call", default=None)
        stock_experts = AllGatherCommImpl.fused_experts
        stock_dispatch = TokenDispatcherWithAllGather.token_dispatch
        stock_combine = TokenDispatcherWithAllGather.token_combine
        stock_project = DeviceOperator.npu_grouped_matmul_gmm2

        def experts(comm, fused_experts_input):
            inputs = fused_experts_input
            if (inputs.hidden_states.shape == (1, N) and inputs.quant.quant_type == QuantType.W8A8
                    and isinstance(comm.token_dispatcher, TokenDispatcherWithAllGather) and not inputs.dynamic_eplb):
                token = active.set(DecodeCall())
                try:
                    return stock_experts(comm, inputs)
                finally:
                    active.reset(token)
            return stock_experts(comm, inputs)

        def dispatch(dispatcher, token_dispatch_input):
            inputs = token_dispatch_input
            result = stock_dispatch(dispatcher, inputs)
            call = active.get()
            if call is not None and inputs.routing.expert_map is None and result.group_list_type == 0:
                call.metadata = result.combine_metadata
                call.expert_ids = inputs.topk_ids.flatten()
            return result

        def gmm2(**kwargs):
            call = active.get()
            if call is None or call.metadata is None:
                return stock_project(**kwargs)
            x, prefix = kwargs["hidden_states"], kwargs["group_list"]
            w = singleton(kwargs["weight"])
            scale = singleton(kwargs["weight_scale"])
            row_scale = kwargs["per_token_scale"].view(-1)
            probabilities = call.metadata.topk_weights
            order = call.metadata.expanded_row_idx.flatten()
            if not (
                x.shape == (SLOTS, K) and x.dtype == torch.int8
                and w.shape == (EXPERTS, K, N) and w.dtype == torch.int8
                and prefix.shape == (EXPERTS,) and prefix.dtype == torch.int64 and kwargs["group_list_type"] == 0
                and kwargs["bias"] is None and not kwargs["use_mxfp_quant"]
                and kwargs["fallback_output_dtype"] in (None, torch.bfloat16)
                and scale.shape == (EXPERTS, N) and scale.dtype == torch.bfloat16
                and row_scale.shape == (SLOTS,) and row_scale.dtype == torch.float32
                and probabilities.shape == (1, SLOTS) and probabilities.dtype == torch.bfloat16
                and call.expert_ids.shape == order.shape == (SLOTS,)
                and order.dtype == torch.int32 and call.expert_ids.dtype in (torch.int32, torch.int64)
            ):
                if not self._down_rejections:
                    payload = (x, w, prefix, scale, row_scale, probabilities, call.expert_ids, order)
                    signature = [(str(t.dtype), tuple(t.shape)) for t in payload]
                    self._down_rejections.append(signature + [str(kwargs["fallback_output_dtype"])])
                    print("FLAGOS_DOWN_UNSUPPORTED_SIGNATURE", self.rank, self._down_rejections[0], flush=True)
                return stock_project(**kwargs)
            native = getattr(self,"_native_down",None)
            use_native = native is not None and native.enabled
            raw = native.project(x,w) if use_native else project(x,w,prefix,row_scale,scale,raw=True)
            call.output = tail(raw, prefix, order, row_scale, scale, probabilities, raw=True,
                               expert_ids=call.expert_ids, tile=256)
            if use_native:
                native.observe(x,w,raw,order,row_scale,scale,probabilities,call.output)
            self._down_calls += 1
            return call.output

        def combine(dispatcher, hidden_states, combine_metadata, bias=None):
            metadata = combine_metadata
            call = active.get()
            if call is None or call.output is None:
                return stock_combine(dispatcher, hidden_states, metadata, bias=bias)
            assert hidden_states is call.output and metadata is call.metadata and bias is None
            return hidden_states.view(metadata.restore_shape)

        AllGatherCommImpl.fused_experts = experts
        TokenDispatcherWithAllGather.token_dispatch = dispatch
        TokenDispatcherWithAllGather.token_combine = combine
        DeviceOperator.npu_grouped_matmul_gmm2 = staticmethod(gmm2)

    def flagos_decode_down_state(self):
        return dict(rank=self.rank, down_enabled=self._down_enabled, down_before_replay=self._down_calls,
                    gate_up_enabled=self._gate_up_enabled, gate_up_before_replay=self._gate_up_calls,
                    unsupported_signatures=self._down_rejections)
