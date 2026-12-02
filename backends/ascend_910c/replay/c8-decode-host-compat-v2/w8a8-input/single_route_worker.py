"""Use the verified fixed-shape dispatch for W8A8 single-token MoE replay."""
from contextvars import ContextVar
import os

import torch

from decode_down_worker import DownMoveWorker
from decode_single_route import EXPERTS, SLOTS, WIDTH, split_route, split_route_indexed
from indexed_gate_overlay import ENABLED


class SingleRouteWorker(DownMoveWorker):
    def load_model(self):
        super().load_model()
        mode = os.environ["FLAGOS_ROUTE_MODE"]
        assert mode in ("stock", "parallel4")
        self._fast_route = mode == "parallel4"
        self._route_calls = 0
        self._route_fallback = []
        if self._fast_route:
            x = torch.zeros((1, WIDTH), device=self.device, dtype=torch.bfloat16)
            ids = torch.arange(SLOTS, device=self.device, dtype=torch.int32).view(1, SLOTS)
            y, order, prefix, scale = split_route(x, ids)
            assert y.count_nonzero().item() == scale.count_nonzero().item() == 0
            assert order.equal(ids.flatten()) and prefix[-1].item() == SLOTS
            self._install_single_route()

    def _install_single_route(self):
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
        from vllm_ascend.quantization.quant_type import QuantType

        selected = ContextVar("flagos_single_decode_route", default=False)
        stock_dispatch = TokenDispatcherWithAllGather.token_dispatch
        stock_init = DeviceOperator.npu_moe_init_routing

        def dispatch(dispatcher, token_dispatch_input):
            self._indexed_sorted_experts = None
            data = token_dispatch_input
            if not (
                data.hidden_states.shape == (1, WIDTH)
                and data.hidden_states.dtype == torch.bfloat16
                and data.quant.quant_type == QuantType.W8A8 and data.quant.dispatch_with_quant
                and data.routing.expert_map is None and data.routing.pertoken_scale is None
                and not data.routing.apply_router_weight_on_input
            ):
                return stock_dispatch(dispatcher, data)
            state = selected.set(True)
            try:
                return stock_dispatch(dispatcher, data)
            finally:
                selected.reset(state)

        def init(hidden_states, topk_ids, **params):
            if not selected.get():
                return stock_init(hidden_states, topk_ids, **params)
            compatible = (
                hidden_states.is_contiguous()
                and topk_ids.shape == (1, SLOTS) and topk_ids.is_contiguous()
                and topk_ids.dtype in (torch.int32, torch.int64)
                and params["active_num"] == SLOTS and params["expert_num"] == EXPERTS
                and tuple(params["active_expert_range"]) == (0, EXPERTS)
                and params["expert_tokens_num_type"] == 1 and params["expert_tokens_num_flag"]
                and params["quant_mode"] == 1 and params["scale"] is None
            )
            if compatible:
                self._route_calls += 1
                if self._indexed_gate is not None:
                    route, self._indexed_sorted_experts = split_route_indexed(hidden_states, topk_ids)
                    return route
                return split_route(hidden_states, topk_ids)
            if not self._route_fallback:
                self._route_fallback.append({
                    "ids_shape": tuple(topk_ids.shape), "ids_dtype": str(topk_ids.dtype),
                    "contiguous": hidden_states.is_contiguous() and topk_ids.is_contiguous(),
                    "quant_mode": params["quant_mode"], "group_mode": params["expert_tokens_num_type"],
                    "active_num": params["active_num"], "expert_num": params["expert_num"],
                })
            return stock_init(hidden_states, topk_ids, **params)

        TokenDispatcherWithAllGather.token_dispatch = dispatch
        DeviceOperator.npu_moe_init_routing = staticmethod(init)

    def flagos_single_route_state(self):
        return {"rank": self.rank, "fast_route": self._fast_route, "captured_routes": self._route_calls,
                "fallback_signatures": self._route_fallback}
