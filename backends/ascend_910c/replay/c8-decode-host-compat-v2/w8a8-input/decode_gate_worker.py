"""Install the verified INT32 GMM and TLE epilogue before ACLGraph capture."""
import os

import torch

from decode_gate_up import EXPERTS, GATE_UP, INPUT, ROWS, cann_dot, epilogue
from decode_telemetry import TelemetryWorker
from indexed_gate_overlay import ENABLED, IndexedGate


class GateUpDecodeWorker(TelemetryWorker):
    def load_model(self):
        super().load_model()
        self._gate_up_enabled = os.environ["FLAGOS_DECODE_GATE_UP"] == "1"
        self._gate_up_calls = 0
        if self._gate_up_enabled:
            self._prepare_gate_up()

    def _prepare_gate_up(self):
        from vllm_ascend.device.device_op import DeviceOperator

        self._indexed_gate = IndexedGate(self) if ENABLED else None
        self._indexed_sorted_experts = None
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
            if self._indexed_gate is not None and self._indexed_sorted_experts is not None:
                self._gate_up_calls += 1
                return self._indexed_gate.run(x, weight, groups, kwargs["x_scale"].view(-1),
                                              kwargs["weight_scale"], self._indexed_sorted_experts)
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



    def flagos_indexed_gate_start_verification(self):
        return self._indexed_gate.start_verification()

    def flagos_indexed_gate_verify(self):
        return self._indexed_gate.verify() if self._indexed_gate is not None else {"rank": self.rank, "captured_calls": 0}

    def flagos_build_native_graph(self):
        from vllm_ascend.compilation import acl_graph

        runner = self.model_runner
        model = runner.model
        assert isinstance(model, acl_graph.ACLGraphWrapper) and self._indexed_gate is None
        entry = model.concrete_aclgraph_entries
        params = acl_graph.get_graph_params()
        assert len(entry) == 1 and params is not None and all(g.aclgraph is not None for g in entry.values())
        torch.npu.synchronize()
        self._flagos_pair_graphs = {"control": (entry, params, model.graph_pool, None)}
        model.concrete_aclgraph_entries = {}
        model.graph_pool = torch.npu.graph_pool_handle()
        acl_graph._graph_params = None
        capture_sizes = sorted({key.num_tokens for key in entry})
        assert capture_sizes == [1]
        acl_graph.set_graph_params(capture_sizes)
        self._indexed_gate = IndexedGate(self)
        try:
            used_bytes = runner.capture_model()
            new = model.concrete_aclgraph_entries
            assert set(new) == set(entry) and all(g.aclgraph is not None for g in new.values())
            assert self._indexed_gate.captured == 48 and len(self._indexed_gate.weights) == 48
            assert new is not entry and all(new[key].aclgraph is not entry[key].aclgraph for key in entry)
            self._flagos_pair_graphs["native"] = (new, acl_graph.get_graph_params(), model.graph_pool, self._indexed_gate)
        finally:
            self.flagos_pair_select_graph("control")
        return dict(rank=self.rank, separate_graphs=True, checked_capture_batch=capture_sizes,
                    extra_graph_bytes=used_bytes, extra_weight_bytes=0)

    def flagos_pair_select_graph(self, mode):
        from vllm_ascend.compilation import acl_graph

        torch.npu.synchronize()
        entries, params, pool, gate = self._flagos_pair_graphs[mode]
        runner = self.model_runner
        runner.model.concrete_aclgraph_entries = entries
        acl_graph._graph_params = params
        runner.model.graph_pool = pool
        self._indexed_gate = gate
        return dict(rank=self.rank, graph=mode, entries=len(entries))
