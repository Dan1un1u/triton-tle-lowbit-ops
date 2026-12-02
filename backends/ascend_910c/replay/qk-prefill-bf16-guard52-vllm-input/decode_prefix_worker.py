"""Capture decode with expert prefixes produced by the existing dispatcher."""
from collections import Counter
from contextvars import ContextVar
import csv
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path

import torch
import torch_npu
from vllm_ascend.worker.worker import NPUWorker


def install_prefix_dispatch():
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
    from vllm_ascend.quantization.quant_type import QuantType

    enabled = ContextVar("flagos_decode_requires_prefix", default=False)
    stock_dispatch = TokenDispatcherWithAllGather.token_dispatch
    stock_init = DeviceOperator.npu_moe_init_routing
    custom = torch.ops._C_ascend.npu_moe_init_routing_custom

    def dispatch(dispatcher, token_dispatch_input):
        data = token_dispatch_input
        if data.quant.quant_type != QuantType.W8A8 or data.hidden_states.shape != (1, 2048):
            return stock_dispatch(dispatcher, token_dispatch_input)
        token = enabled.set(True)
        try:
            result = stock_dispatch(dispatcher, token_dispatch_input)
        finally:
            enabled.reset(token)
        assert result.group_list_type == 1 and result.group_list.shape == (128,)
        return replace(result, group_list_type=0)

    def init(hidden_states, topk_ids, **kwargs):
        if not enabled.get():
            return stock_init(hidden_states, topk_ids, **kwargs)
        assert topk_ids.shape == (1, 8) and kwargs["expert_num"] == 128
        assert kwargs["expert_tokens_num_type"] == 1 and kwargs["expert_tokens_num_flag"]
        assert tuple(kwargs["active_expert_range"]) == (0, 128)
        return custom(hidden_states, topk_ids, **{**kwargs, "expert_tokens_num_type": 0})

    TokenDispatcherWithAllGather.token_dispatch = dispatch
    DeviceOperator.npu_moe_init_routing = staticmethod(init)


class DecodeProfileWorker(NPUWorker):
    def load_model(self):
        self._flagos_trace_dir = None
        self._flagos_trace_report = None
        super().load_model()
        if os.environ["FLAGOS_DECODE_PREFIX"] == "1":
            install_prefix_dispatch()

    def flagos_arm_decode_trace(self, target):
        root = Path(target)
        assert root.parent == Path("/result") and root.name in {"counts-trace", "prefix-trace"}
        self._flagos_trace_dir = root / f"rank{self.rank}"
        self._flagos_trace_report = None

    def flagos_decode_trace_state(self):
        assert self._flagos_trace_report is not None
        return self._flagos_trace_report

    def execute_model(self, scheduler_output):
        path = self._flagos_trace_dir
        if path is None or scheduler_output.total_num_scheduled_tokens != 1:
            return super().execute_model(scheduler_output)
        self._flagos_trace_dir = None
        api = torch_npu.profiler
        options = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1, data_simplification=False)
        with api.profile(
            activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
            on_trace_ready=api.tensorboard_trace_handler(str(path)),
            schedule=api.schedule(wait=0, warmup=0, active=1, repeat=1),
            experimental_config=options,
        ) as profile:
            output = super().execute_model(scheduler_output)
            torch.npu.synchronize()
            profile.step()
        files = list(path.rglob("kernel_details.csv"))
        if len(files) != 1:
            self._flagos_trace_report = {"rank": self.rank, "csv_count": len(files), "error": "profiler CSV missing"}
            return output
        source, = files
        with source.open(newline="", encoding="utf-8-sig") as stream:
            records = list(csv.DictReader(stream))
        counts = Counter(row["Type"] for row in records)
        cumsum_us = sum(float(row["Duration(us)"]) for row in records if row["Type"] == "Cumsum")
        self._flagos_trace_report = {
            "rank": self.rank, "csv": str(source.relative_to("/result")), "sha256": sha256(source.read_bytes()).hexdigest(),
            "kernels": len(records), "kernel_types": dict(counts), "cumsum_us": cumsum_us,
        }
        return output
