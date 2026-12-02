"""Private vLLM benchmark overlay for the verified 8K W8A8 MoE path."""
from contextvars import ContextVar
from dataclasses import dataclass
from math import prod

import torch
import torch_npu
import triton
import triton.language as tl


from e2e_bench_common import CHUNK as PREFILL_TOKENS, INPUT_TOKENS, LAYERS
TOP_K = 8
EXPERTS = 128
DOWN_K = 384
HIDDEN = 2048
PREFILL_CALLS = INPUT_TOKENS // PREFILL_TOKENS * LAYERS
VERIFY_CALLS = {0, PREFILL_CALLS // 2 - 1, PREFILL_CALLS - 1}
MODES = {"stock", "fused", "verify", "profile_stock", "profile_fused"}


@triton.jit
def prepare_routes(probs, order, logits, rows, M: tl.constexpr, TILE: tl.constexpr,
                   BANK: tl.constexpr, BANKS: tl.constexpr):
    output = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = output < M
    pos = tl.load(order + output, live, other=0).to(tl.int32)
    value = tl.full((TILE,), 0, tl.bfloat16)
    ix = tl.arange(0, BANK)
    for bank in tl.static_range(BANKS):
        start = bank * BANK
        source = tl.load(probs + start + ix, start + ix < M, other=0)
        local = pos - start
        selected = tl.gather(source, tl.maximum(0, tl.minimum(BANK - 1, local)), axis=0)
        value = tl.where((local >= 0) & (local < BANK), selected, value)
    tl.store(logits + output, value.to(tl.float32), live)
    tl.store(rows + output, (pos // 8).to(tl.int64), live)


def prepare_metadata(probs, sorted_assignments):
    size = PREFILL_TOKENS * TOP_K
    assert probs.shape == (PREFILL_TOKENS, TOP_K) and probs.dtype == torch.bfloat16
    assert sorted_assignments.shape == (size,) and sorted_assignments.dtype == torch.int32
    logits = torch.empty(size, dtype=torch.float32, device=probs.device)
    rows = torch.empty(size, dtype=torch.int64, device=probs.device)
    tile, bank = 1024, 16384
    compiled = prepare_routes[(triton.cdiv(size, tile),)](
        probs, sorted_assignments, logits, rows, size, tile, bank, triton.cdiv(size, bank),
        num_warps=4, multibuffer=False,
    )
    return logits, rows, compiled


def singleton(entries):
    if isinstance(entries, (tuple, list)):
        value, = entries
        return value
    return entries


def relative_l2(actual, target):
    actual, target = actual.float(), target.float()
    return ((actual - target).norm() / target.norm()).item()


def check_pytorch_sample(output, metadata, kwargs, sorted_assignments, ordinal):
    """Use actual integer operands and independent CPU dot/scale/reduce."""
    groups = kwargs["group_list"].cpu().long()
    assert kwargs["group_list_type"] == 1
    inverse = sorted_assignments.cpu().long().argsort()
    token_ids = torch.tensor((0, 7, 155, 3529, 6141, 8191), dtype=torch.long)
    expert_rows = inverse.view(PREFILL_TOKENS, TOP_K)[token_ids].flatten()
    experts = torch.searchsorted(groups.cumsum(0), expert_rows, right=True)
    codes = kwargs["hidden_states"].index_select(0, expert_rows.to(output.device)).cpu()
    row_scale = kwargs["per_token_scale"].flatten().index_select(0, expert_rows.to(output.device)).cpu()
    weights = torch_npu.npu_format_cast(singleton(kwargs["weight"]), 2)
    channel = singleton(kwargs["weight_scale"])
    selected = experts.unique(sorted=True)
    expert_weights = weights.index_select(0, selected.to(output.device)).cpu()
    expert_channel = channel.index_select(0, selected.to(output.device)).cpu().float()
    by_expert = {}
    for local, expert in enumerate(selected.tolist()):
        by_expert[expert] = (expert_weights[local].int(), expert_channel[local])
    values = []
    for row, expert in enumerate(experts.tolist()):
        weight, channel_scale = by_expert[expert]
        acc = codes[row:row + 1].int() @ weight
        values.append((acc.float() * row_scale[row] * channel_scale).bfloat16())
    probs = metadata.topk_weights.index_select(0, token_ids.to(output.device)).cpu().float()
    expected = (torch.cat(values).view(-1, TOP_K, HIDDEN).float() * probs[:, :, None]).sum(1).bfloat16()
    actual = output.index_select(0, token_ids.to(output.device)).cpu()
    error = relative_l2(actual, expected)
    assert error < 0.01, (ordinal, "real inputs CPU reference", error)
    return {"ordinal": ordinal, "sample_tokens": token_ids.tolist(), "pytorch_relative_l2": error}


@dataclass
class EligibleCall:
    ordinal: int
    fused: bool
    verify: bool
    profile: bool
    metadata: object = None
    fused_output: object = None
    start_down: object = None


class MoeRuntime:
    def __init__(self, rank):
        self.rank = rank
        self.call = ContextVar("flagos_moe_call", default=None)
        self.cached_scales = {}
        self.mode = "stock"
        self.events = {}
        self.counts = {}
        self.samples = []
        self.kernel_hash = None
        self.set_mode("stock")

    def set_mode(self, mode):
        assert mode in MODES
        self.mode = mode
        self.counts = dict(eligible=0, stock_gmm2=0, fused_gmm2=0, sorted_dispatch=0,
                           stock_combine=0, fused_combine=0)
        self.events = {"dispatch": [], "down_combine": []}
        self.samples = []
        return self.snapshot()

    def snapshot(self):
        return {"rank": self.rank, "mode": self.mode, **self.counts,
                "cached_scales": len(self.cached_scales), "metadata_kernel_hash": self.kernel_hash,
                "checks": list(self.samples)}

    def stage_times(self):
        torch.npu.synchronize()
        return {name: [start.elapsed_time(end) * 1000 for start, end in pairs]
                for name, pairs in self.events.items()}

    def cached_fp32(self, scale):
        key = scale.data_ptr()
        entry = self.cached_scales.get(key)
        if entry is None:
            entry = (scale, scale.float().contiguous())
            self.cached_scales[key] = entry
        return entry[1]

    def install(self):
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
        from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
        from vllm_ascend.quantization.quant_type import QuantType

        stock_experts = AllGatherCommImpl.fused_experts
        stock_init = DeviceOperator.npu_moe_init_routing
        stock_dispatch = TokenDispatcherWithAllGather.token_dispatch
        stock_gmm2 = DeviceOperator.npu_grouped_matmul_gmm2
        stock_combine = TokenDispatcherWithAllGather.token_combine
        init_custom = torch.ops._C_ascend.npu_moe_init_routing_custom
        assert "row_idx_type" in str(init_custom._schemas)

        def experts(comm, fused_experts_input):
            data = fused_experts_input
            tokens = prod(data.hidden_states.shape[:-1])
            if tokens != PREFILL_TOKENS or data.quant.quant_type != QuantType.W8A8:
                return stock_experts(comm, fused_experts_input)
            assert isinstance(comm.token_dispatcher, TokenDispatcherWithAllGather)
            assert not data.dynamic_eplb
            mode = self.mode
            ordinal = self.counts["eligible"]
            self.counts["eligible"] += 1
            call = EligibleCall(ordinal, mode in {"fused", "verify", "profile_fused"},
                                mode == "verify" and ordinal in VERIFY_CALLS, mode.startswith("profile_"))
            token = self.call.set(call)
            try:
                return stock_experts(comm, fused_experts_input)
            finally:
                self.call.reset(token)

        def init(hidden_states, topk_ids, **kwargs):
            call = self.call.get()
            if call is None or not call.fused:
                return stock_init(hidden_states, topk_ids, **kwargs)
            assert hidden_states.shape == (PREFILL_TOKENS, HIDDEN)
            assert topk_ids.shape == (PREFILL_TOKENS, TOP_K)
            assert kwargs["expert_num"] == EXPERTS and tuple(kwargs["active_expert_range"]) == (0, EXPERTS)
            assert kwargs["active_num"] == PREFILL_TOKENS * TOP_K and kwargs["quant_mode"] == 1
            result = init_custom(hidden_states, topk_ids, row_idx_type=1, **kwargs)
            self.counts["sorted_dispatch"] += 1
            if call.verify:
                stock = stock_init(hidden_states, topk_ids, **kwargs)
                for index in (0, 2, 3):
                    assert torch.equal(result[index], stock[index]), (call.ordinal, "dispatch", index)
                order = result[1].cpu().flatten().long()
                assert torch.equal(order.argsort().int(), stock[1].abs().cpu().flatten())
            return result

        def dispatch(dispatcher, token_dispatch_input):
            call = self.call.get()
            if call is not None and call.profile:
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
            result = stock_dispatch(dispatcher, token_dispatch_input)
            if call is not None:
                call.metadata = result.combine_metadata
                if call.profile:
                    end.record()
                    self.events["dispatch"].append((start, end))
            return result

        def gmm2(**kwargs):
            call = self.call.get()
            if call is None:
                return stock_gmm2(**kwargs)
            if call.profile:
                call.start_down = torch.npu.Event(enable_timing=True)
                call.start_down.record()
            if not call.fused:
                self.counts["stock_gmm2"] += 1
                return stock_gmm2(**kwargs)
            assert call.metadata is not None
            x = kwargs["hidden_states"]
            w = singleton(kwargs["weight"])
            scale = singleton(kwargs["weight_scale"])
            row_scales = kwargs["per_token_scale"]
            dtype = kwargs["fallback_output_dtype"]
            assert x.shape == (PREFILL_TOKENS * TOP_K, DOWN_K) and x.dtype == torch.int8
            assert w.shape == (EXPERTS, DOWN_K, HIDDEN) and w.dtype == torch.int8
            assert torch_npu.get_npu_format(w) == 29
            assert row_scales.dtype == torch.float32 and row_scales.numel() == x.shape[0]
            assert scale.shape == (EXPERTS, HIDDEN) and dtype == torch.bfloat16
            assert kwargs["group_list_type"] == 1 and kwargs["bias"] is None
            assert not kwargs["use_mxfp_quant"]
            probs = call.metadata.topk_weights.contiguous()
            sorted_assignments = call.metadata.expanded_row_idx.flatten()
            logits, indices, compiled = prepare_metadata(probs, sorted_assignments)
            if self.kernel_hash is None:
                self.kernel_hash = compiled.hash
            native = torch_npu.npu_grouped_matmul_finalize_routing(
                x, w, kwargs["group_list"], scale=self.cached_fp32(scale), pertoken_scale=row_scales,
                logit=logits, row_index=indices, output_bs=PREFILL_TOKENS, group_list_type=1,
            )
            output = native.bfloat16()
            self.counts["fused_gmm2"] += 1
            call.fused_output = output
            if call.verify:
                expert = stock_gmm2(**kwargs)
                inverse = sorted_assignments.cpu().long().argsort().int().to(x.device)
                expected = torch_npu.npu_moe_token_unpermute(permuted_tokens=expert,
                                                            sorted_indices=inverse, probs=probs)
                error = relative_l2(output, expected)
                assert error < 0.01, (call.ordinal, "full runtime output", error)
                checked = check_pytorch_sample(output, call.metadata, kwargs, sorted_assignments, call.ordinal)
                checked["full_cann_relative_l2"] = error
                checked["dispatcher_codes_scales_counts_equal"] = True
                self.samples.append(checked)
            return output

        def combine(dispatcher, hidden_states, combine_metadata, bias=None):
            call = self.call.get()
            if call is None or not call.fused:
                output = stock_combine(dispatcher, hidden_states, combine_metadata, bias=bias)
                if call is not None:
                    self.counts["stock_combine"] += 1
            else:
                assert bias is None and hidden_states is call.fused_output
                self.counts["fused_combine"] += 1
                output = hidden_states.view(combine_metadata.restore_shape)
            if call is not None and call.profile:
                assert call.start_down is not None
                end = torch.npu.Event(enable_timing=True)
                end.record()
                self.events["down_combine"].append((call.start_down, end))
            return output

        AllGatherCommImpl.fused_experts = experts
        DeviceOperator.npu_moe_init_routing = staticmethod(init)
        DeviceOperator.npu_grouped_matmul_gmm2 = staticmethod(gmm2)
        TokenDispatcherWithAllGather.token_dispatch = dispatch
        TokenDispatcherWithAllGather.token_combine = combine


class MoeBenchmarkWorker:
    def flagos_moe_select(self, mode):
        from vllm.distributed import get_tensor_model_parallel_rank

        if not hasattr(self, "_flagos_moe"):
            self._flagos_moe = MoeRuntime(get_tensor_model_parallel_rank())
            self._flagos_moe.install()
        return self._flagos_moe.set_mode(mode)

    def flagos_moe_state(self, stage_times=False):
        state = self._flagos_moe.snapshot()
        if stage_times:
            state["stage_us"] = self._flagos_moe.stage_times()
        return state
