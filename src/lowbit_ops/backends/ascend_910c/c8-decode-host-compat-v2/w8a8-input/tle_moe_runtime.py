"""Install the verified TLE down projection in the private vLLM benchmark worker."""
from pathlib import Path

import torch
import torch_npu

from dma_runtime import BINARIES, LAYOUTS, launch, link_atomic
from hybrid_attention import HybridBenchmarkWorker
from live_route_kernels import BK
from meta_clear_kernels import initialize
from runtime_overlay import (
    DOWN_K, EXPERTS, HIDDEN, PREFILL_TOKENS, TOP_K, MoeRuntime, prepare_metadata, relative_l2, singleton,
)


ARM = "direct"
BM, BN = LAYOUTS[ARM]
CLEAR_TILE = 8192
TLE_MODES = {"tle": "fused", "profile_tle": "profile_fused", "verify_tle": "verify"}


def independent_reference(output, kwargs, probs, assignments, ordinal, *, narrow=False):
    """Run the same INT32 dot and FP32 scale/route contract in CPU PyTorch."""
    full = ordinal == 0 and PREFILL_TOKENS == 8192
    counts = kwargs["group_list"].cpu().long()
    forward = assignments.cpu().long()
    inverse = forward.argsort()
    halfway = PREFILL_TOKENS // 2
    samples = (0, 7, 155, halfway - 1, halfway, halfway + 1, PREFILL_TOKENS - 2, PREFILL_TOKENS - 1)
    token_ids = torch.arange(PREFILL_TOKENS) if full else torch.tensor(samples)
    rows, perm = inverse.view(PREFILL_TOKENS, TOP_K)[token_ids].flatten().sort()
    owners = torch.searchsorted(counts.cumsum(0), rows, right=True)
    experts, sizes = owners.unique_consecutive(return_counts=True)
    act = kwargs["hidden_states"]
    scales = kwargs["per_token_scale"].view(-1)
    if not full:
        row_indices = rows.to(output.device)
        act = act.index_select(0, row_indices)
        scales = scales.index_select(0, row_indices)
    act, scales = act.cpu(), scales.cpu()
    route_scale = probs.cpu().reshape(-1).float()[forward[rows]]
    folded_scale = scales.float() * route_scale
    weights = torch_npu.npu_format_cast(singleton(kwargs["weight"]), 2)
    channels = singleton(kwargs["weight_scale"])
    if not full:
        expert_indices = experts.to(output.device)
        weights = weights.index_select(0, expert_indices)
        channels = channels.index_select(0, expert_indices)
    weights, channels = weights.cpu(), channels.cpu().float()
    contributions = torch.empty((rows.numel(), HIDDEN), dtype=torch.float32)
    first = 0
    for local, (expert, size) in enumerate(zip(experts.tolist(), sizes.tolist())):
        last = first + size
        index = expert if full else local
        a, w = act[first:last], weights[index].contiguous()
        try:
            acc = torch._int_mm(a, w)
        except RuntimeError:
            acc = a.int() @ w.int()
        deq = acc.float()
        if narrow:
            deq = (deq / 128.0).half().float() * 128.0
        contributions[first:last] = deq * folded_scale[first:last, None] * channels[index]
        first = last
    expected = contributions[perm.argsort()].view(-1, TOP_K, HIDDEN).sum(1).bfloat16()
    actual = output.cpu() if full else output.index_select(0, token_ids.to(output.device)).cpu()
    error = relative_l2(actual, expected)
    assert error < 0.01, (ordinal, "same-contract PyTorch relative L2", error)
    return {"ordinal": ordinal, "reference_tokens": len(token_ids), "relative_l2": error,
            "full_output": full, "expert_counts": counts.tolist()}


class TleMoeRuntime(MoeRuntime):
    def __init__(self, rank):
        self.tle_mode = None
        self.tle_arm = ARM
        self.tle_launches = 0
        self.tle_weights = {}
        self.tle_kernels = {}
        self.tle_binary_sha256 = None
        self.tle_scale_dtypes = None
        super().__init__(rank)

    def set_mode(self, mode):
        self.tle_mode = mode if mode in TLE_MODES else None
        self.tle_launches = 0
        return super().set_mode(TLE_MODES.get(mode, mode))

    def snapshot(self):
        state = super().snapshot()
        if self.tle_mode is not None:
            state["mode"] = self.tle_mode
        state.update(tle_gmm2=self.tle_launches, tle_binary_sha256=self.tle_binary_sha256,
                     tle_packed_layers=len(self.tle_weights),
                     tle_packed_bytes=sum(t.numel() * t.element_size() for _, t in self.tle_weights.values()),
                     tle_scale_dtypes=self.tle_scale_dtypes)
        return state

    def pack_weight(self, weight):
        key = weight.data_ptr()
        cached = self.tle_weights.get(key)
        if cached is None:
            assert weight.shape == (EXPERTS, DOWN_K, HIDDEN) and weight.dtype == torch.int8
            assert torch_npu.get_npu_format(weight) == 29
            nd = torch_npu.npu_format_cast(weight, 2).contiguous()
            packed = nd.view(EXPERTS, DOWN_K // BK, BK, HIDDEN // BN, BN).permute(0, 3, 1, 4, 2).contiguous()
            assert packed.dtype == torch.int8 and packed.shape == (EXPERTS, HIDDEN // BN, DOWN_K // BK, BN, BK)
            self.tle_weights[key] = (weight, packed)
            return packed
        return cached[1]

    def install(self):
        from vllm_ascend.device.device_op import DeviceOperator

        super().install()
        original = DeviceOperator.npu_grouped_matmul_gmm2

        def gmm2(**kwargs):
            call = self.call.get()
            if call is None or not call.fused or self.tle_mode is None:
                return original(**kwargs)
            if call.profile:
                call.start_down = torch.npu.Event(enable_timing=True)
                call.start_down.record()
            result = self.tle_gmm2(call, kwargs)
            call.fused_output = result
            self.counts["fused_gmm2"] += 1
            self.tle_launches += 1
            return result

        DeviceOperator.npu_grouped_matmul_gmm2 = staticmethod(gmm2)

    def tle_gmm2(self, call, kwargs):
        assert call.metadata is not None
        x = kwargs["hidden_states"]
        w = singleton(kwargs["weight"])
        channels = singleton(kwargs["weight_scale"])
        row_scales = kwargs["per_token_scale"].view(-1)
        counts = kwargs["group_list"]
        probs = call.metadata.topk_weights.contiguous()
        assignments = call.metadata.expanded_row_idx.flatten()
        rows = PREFILL_TOKENS * TOP_K
        assert x.shape == (rows, DOWN_K) and x.dtype == torch.int8 and x.is_contiguous()
        assert kwargs["group_list_type"] == 1 and kwargs["bias"] is None and not kwargs["use_mxfp_quant"]
        assert kwargs["fallback_output_dtype"] == torch.bfloat16
        assert channels.shape == (EXPERTS, HIDDEN) and channels.dtype == torch.bfloat16 and channels.is_contiguous()
        assert row_scales.dtype == torch.float32 and row_scales.numel() == rows
        assert counts.shape == (EXPERTS,) and counts.dtype in (torch.int32, torch.int64)
        assert probs.shape == (PREFILL_TOKENS, TOP_K) and probs.dtype == torch.bfloat16
        assert assignments.shape == (rows,) and assignments.dtype == torch.int32
        packed = self.pack_weight(w)
        accumulator = torch.empty((PREFILL_TOKENS, HIDDEN), dtype=torch.float32, device=x.device)
        variant = self.tle_arm
        folded, ids, plan = initialize(counts,probs,assignments,row_scales,BM,accumulator,CLEAR_TILE,
                                        scale_rebase=128.0 if variant=='half' else 1.0)
        if variant not in self.tle_kernels:
            workspace = Path("/result") / f"tle-linked-rank{self.rank}"
            self.tle_kernels[variant] = link_atomic(
                workspace, x, packed, folded, channels, plan, ids, accumulator, arm=variant,
            )
            self.tle_scale_dtypes = [str(row_scales.dtype), str(channels.dtype)]
            print("FLAGOS_E2E_TLE_LINK", self.rank, BINARIES[variant], counts.dtype, flush=True)
        self.tle_binary_sha256 = BINARIES[variant]
        if call.profile:
            kernel_start = torch.npu.Event(enable_timing=True)
            kernel_end = torch.npu.Event(enable_timing=True)
            kernel_start.record()
        launch(self.tle_kernels, variant, x, packed, folded, channels, plan, ids, accumulator)
        if call.profile:
            kernel_end.record()
            self.events.setdefault("grouped_kernel", []).append((kernel_start, kernel_end))
        output = accumulator.bfloat16()
        if call.verify:
            logits, token_rows, _ = prepare_metadata(probs, assignments)
            cann = torch_npu.npu_grouped_matmul_finalize_routing(
                x, w, counts, scale=self.cached_fp32(channels), pertoken_scale=row_scales,
                logit=logits, row_index=token_rows, output_bs=PREFILL_TOKENS, group_list_type=1,
            ).bfloat16()
            full_error = relative_l2(output, cann)
            assert full_error < 0.01, (call.ordinal, "full CANN relative L2", full_error)
            check = independent_reference(output,kwargs,probs,assignments,call.ordinal,narrow=variant=="half")
            check["full_cann_relative_l2"] = full_error
            self.samples.append(check)
            print("FLAGOS_E2E_TLE_REFERENCE", self.rank, call.ordinal, check["reference_tokens"],
                  check["relative_l2"], full_error, flush=True)
        return output


class CombinedBenchmarkWorker(HybridBenchmarkWorker):
    def flagos_moe_residency_select(self, variant):
        assert variant in ("direct", "bundle", "resident", "half")
        if not hasattr(self, "_flagos_moe"):
            self.flagos_moe_select("stock")
        self._flagos_moe.tle_arm = variant
        return BINARIES[variant]

    def flagos_moe_select(self, mode):
        from vllm.distributed import get_tensor_model_parallel_rank

        if not hasattr(self, "_flagos_moe"):
            self._flagos_moe = TleMoeRuntime(get_tensor_model_parallel_rank())
            self._flagos_moe.install()
        return self._flagos_moe.set_mode(mode)
