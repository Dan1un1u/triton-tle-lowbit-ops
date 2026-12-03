"""Dispatch registration for TianGai when the pinned FL stack runs without FlagGems."""

from functools import wraps

import torch
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def topk_softmax(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize=False):
    from ixformer.inference import functions as ixf

    if gating_output.size(0) == 0:
        return topk_weights, topk_ids
    logits = gating_output.to(torch.float32).contiguous()
    indices = topk_ids
    if indices.dtype != torch.int32 or not indices.is_contiguous():
        indices = torch.empty(topk_ids.shape, device=topk_ids.device, dtype=torch.int32)
    ixf.vllm_moe_topk_softmax(topk_weights, indices, token_expert_indices, logits)
    if renormalize:
        topk_weights.div_(topk_weights.sum(dim=-1, keepdim=True))
    if indices is not topk_ids:
        topk_ids.copy_(indices)
    return topk_weights, topk_ids


def moe_align_block_size(topk_ids, block_size, num_experts, expert_map=None,
                         pad_sorted_ids=False, ignore_invalid_experts=False):
    from ixformer.inference import functions as ixf

    assignments = topk_ids.numel()
    workspace_size = assignments + num_experts * (block_size - 1)
    if pad_sorted_ids:
        workspace_size = (workspace_size + block_size - 1) // block_size * block_size
    capacity = workspace_size
    if assignments < num_experts:
        capacity = min(capacity, assignments * block_size)
    blocks = (capacity + block_size - 1) // block_size
    options = dict(device=topk_ids.device, dtype=torch.int32)
    padded_count = torch.zeros(1, **options)
    if not assignments:
        return torch.empty(0, **options), torch.empty(0, **options), padded_count

    # ixFormer writes the assigned positions. vLLM uses the assignment count as the padding sentinel.
    sorted_ids = torch.full((workspace_size,), assignments, **options)
    expert_ids = torch.full((assignments + num_experts,), -1, **options)
    ixf.vllm_moe_align_block_size(topk_ids.to(torch.int32).contiguous(), num_experts,
                                block_size, sorted_ids, expert_ids, padded_count)
    sorted_ids = sorted_ids[:capacity]
    expert_ids = expert_ids[:blocks]
    if expert_map is None:
        return sorted_ids, expert_ids, padded_count

    block_indices = torch.arange(blocks, device=topk_ids.device)
    live_blocks = block_indices < padded_count // block_size
    mapped = expert_map.index_select(0, expert_ids.clamp_min(0).long())
    mapped = torch.where(live_blocks, mapped, -1).to(torch.int32)
    if not ignore_invalid_experts:
        return sorted_ids, mapped, padded_count

    # Keep the output capacity fixed so expert-parallel masking is graph-safe.
    keep = mapped >= 0
    order = torch.argsort((~keep).to(torch.int32), stable=True)
    positions = torch.arange(capacity, device=topk_ids.device)
    sources = order[positions // block_size] * block_size + positions % block_size
    packed = sorted_ids.index_select(0, sources.clamp_max(capacity - 1))
    padded_count = (keep.sum(dtype=torch.int32) * block_size).reshape(1)
    packed = torch.where(positions < padded_count, packed, assignments)
    return packed, mapped.index_select(0, order), padded_count


def _with_availability(fn, is_available):
    @wraps(fn)
    def available_impl(*args, **kwargs):
        return fn(*args, **kwargs)

    available_impl._is_available = is_available
    return available_impl


def register_builtins(registry):
    from .reference import ReferenceBackend

    reference = ReferenceBackend()
    reference_ops = (
        "silu_and_mul", "gelu_and_mul", "rms_norm", "rotary_embedding", "attention_backend",
        "moe_align_block_size", "moe_sum", "topk_softmax", "invoke_fused_moe_triton_kernel",
        "grouped_topk",
    )
    implementations = []
    # Different FL builds expose different reference methods. Register each available method.
    for name in reference_ops:
        fn = getattr(reference, name, None)
        if callable(fn):
            implementations.append(OpImpl(
                op_name=name, impl_id="reference.torch", kind=BackendImplKind.REFERENCE,
                fn=_with_availability(fn, reference.is_available), vendor=None,
                priority=BackendPriority.REFERENCE,
            ))
    for fn in (topk_softmax, moe_align_block_size):
        implementations.append(OpImpl(
            op_name=fn.__name__, impl_id="vendor.iluvatar.ixformer", kind=BackendImplKind.VENDOR,
            fn=fn, vendor="iluvatar", priority=BackendPriority.VENDOR,
        ))
    registry.register_many(implementations)
