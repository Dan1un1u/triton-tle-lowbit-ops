"""Attach module names and phase boundaries to an audited graph request."""

from functools import wraps

import torch

from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_official_aiter_graph import AuditWorker


def annotate(owner, attribute, label, worker):
    original = getattr(owner, attribute, None)
    if not callable(original):
        return False

    @wraps(original)
    def wrapped(*args, **kwargs):
        if worker._bw_profiler is None:
            return original(*args, **kwargs)
        with torch.profiler.record_function(f"BW_MODULE::{label}"):
            return original(*args, **kwargs)

    setattr(owner, attribute, wrapped)
    return True


class ProfilingMixin:
    def install_native_audit(self, tokens):
        evidence = super().install_native_audit(tokens)
        self._bw_profiler = None
        self._bw_phase = None
        runner = self.model_runner
        execute_model = runner.execute_model

        def execute(output, *args, **kwargs):
            count = output.total_num_scheduled_tokens
            if self._bw_profiler is None or not count:
                return execute_model(output, *args, **kwargs)
            phase = "PREFILL" if count > 1 else "DECODE"
            if self._bw_phase != phase:
                torch.cuda.synchronize()
                with torch.profiler.record_function(f"BW_PHASE_{phase}_BEGIN"):
                    pass
                self._bw_phase = phase
            with torch.profiler.record_function(f"BW_STEP::{phase}"):
                return execute_model(output, *args, **kwargs)

        runner.execute_model = execute
        scopes = {}
        patched = set()

        def add(owner, method, group):
            key = (id(owner), method)
            if key not in patched and annotate(owner, method, group, self):
                patched.add(key)
                scopes[group] = scopes.get(group, 0) + 1

        for name, module in runner.model.named_modules():
            tail = name.rsplit(".", 1)[-1]
            cls = type(module).__name__
            if tail in ("qkv_proj", "o_proj"):
                add(module, "forward", "projection")
            if "RMSNorm" in cls:
                add(module, "forward", "rmsnorm")
            if tail == "rotary_emb":
                add(module, "forward", "rope")
            if name.endswith(".mlp.gate"):
                add(module, "forward", "routing")
            if tail == "experts" and getattr(module, "quant_method", None) is not None:
                add(module, "forward", "moe_dispatch")
                add(module.quant_method, "apply", "moe_core")
                add(module.quant_method, "apply_monolithic", "moe_core")
            if hasattr(module, "kv_cache") and getattr(module, "impl", None) is not None:
                add(module, "forward", "attention")
                add(module.impl, "forward", "attention")
                add(module.impl, "do_kv_cache_update", "kv_update")
        add(runner, "_sample", "sampling")
        add(runner.model, "compute_logits", "lm_head")
        if type(self).__name__ in ("PortableWorker", "Worker"):
            from lowbit_ops.integrations.vllm.hygon_bw1000 import portable_runtime as portable

            for attr, group in {
                "rmsnorm_heads_bf16": "rmsnorm", "rmsnorm_bf16": "rmsnorm",
                "scaled_int8_gemm": "projection", "quantize_rows": "projection_quant",
                "low_bit_paged_attention": "attention", "quantize_token_heads": "attention_quant",
                "write_paged_kv": "kv_update", "grouped_int8_gemm": "moe_matmul",
                "indexed_expert_int8_gemm": "moe_matmul", "swiglu_int8": "swiglu",
                "expert_row_tiles": "routing",
            }.items():
                add(portable, attr, group)
        evidence["profile_scopes"] = scopes
        return evidence

    def start_native_profile(self, filename):
        torch.cuda.synchronize()
        self._bw_phase = None
        self._bw_trace_file = filename
        self._bw_profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, with_stack=False,
        )
        self._bw_profiler.start()
        return self.rank

    def stop_native_profile(self):
        torch.cuda.synchronize()
        with torch.profiler.record_function("BW_PHASE_REQUEST_END"):
            pass
        profile = self._bw_profiler
        profile.stop()
        self._bw_profiler = None
        profile.export_chrome_trace(self._bw_trace_file)
        return self.rank


class NativeProfile(ProfilingMixin, AuditWorker):
    pass
