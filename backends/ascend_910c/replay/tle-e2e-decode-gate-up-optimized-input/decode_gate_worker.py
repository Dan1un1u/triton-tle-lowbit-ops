"""Install the verified INT32 GMM and TLE epilogue before ACLGraph capture."""
import os

import torch

from decode_gate_up import EXPERTS, GATE_UP, INPUT, ROWS, cann_dot, epilogue
from decode_telemetry import TelemetryWorker


class GateUpDecodeWorker(TelemetryWorker):
    def load_model(self):
        super().load_model()
        self._gate_up_enabled = os.environ["FLAGOS_DECODE_GATE_UP"] == "1"
        self._gate_up_calls = 0
        if self._gate_up_enabled:
            self._prepare_gate_up()

    def _prepare_gate_up(self):
        from vllm_ascend.device.device_op import DeviceOperator

        original = DeviceOperator.npu_grouped_matmul_swiglu_quant

        def compatible(kwargs):
            x, w = kwargs["x"], kwargs["weight"]
            return (
                x.shape == (ROWS, INPUT) and x.dtype == torch.int8
                and w.shape == (EXPERTS, INPUT, GATE_UP) and w.dtype == torch.int8
                and kwargs["group_list"].shape == (EXPERTS,) and kwargs["group_list"].dtype == torch.int64
                and kwargs["weight_scale"].shape == (EXPERTS, GATE_UP)
                and kwargs["weight_scale"].dtype == torch.float32 and kwargs["x_scale"].dtype == torch.float32
                and kwargs.get("bias") is None and not kwargs.get("use_mxfp_quant", False)
                and kwargs.get("swiglu_limit", 0) == 0
            )

        def gate_up(**kwargs):
            if not compatible(kwargs):
                return original(**kwargs)
            x, weight, groups = kwargs["x"], kwargs["weight"], kwargs["group_list"]
            raw = cann_dot(x, weight, groups, 0)
            quant, scale = epilogue(raw, groups, kwargs["x_scale"].view(-1), kwargs["weight_scale"])
            self._gate_up_calls += 1
            return quant, scale, raw

        # Populate the JIT cache before creating the decode graph.
        device = self.device
        raw = torch.zeros((ROWS, GATE_UP), dtype=torch.int32, device=device)
        groups = torch.arange(1, EXPERTS + 1, dtype=torch.int64, device=device).clamp_max(ROWS)
        row_scale = torch.ones((ROWS,), dtype=torch.float32, device=device)
        channels = torch.ones((EXPERTS, GATE_UP), dtype=torch.float32, device=device)
        q, s = epilogue(raw, groups, row_scale, channels)
        torch.npu.synchronize()
        assert q.count_nonzero().item() == s.count_nonzero().item() == 0
        DeviceOperator.npu_grouped_matmul_swiglu_quant = staticmethod(gate_up)

    def flagos_decode_gate_up_state(self):
        return {"rank": self.rank, "enabled": self._gate_up_enabled,
                "gate_up_calls_before_replay": self._gate_up_calls}
