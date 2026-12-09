"""Dispatch the fixed-request vLLM check through the shared INT8 pages."""

from pathlib import Path
from types import SimpleNamespace

import torch

from c8_joint_torch_reference import reference
from c8_shared_prefill import C8_PAGE, CONTEXT, DIM, HEADS, KV_HEADS, PAGE, PAGES, QUERY, SharedNZPrefill
from native_first_prefill import check_native_prefix


VERIFY_LAYERS = frozenset({0, 2, 47})
VERIFY_ROWS = (0, 4096, 8128)


def _real_codes(cache, context):
    buffer = cache[: context // C8_PAGE]
    return buffer.permute(0, 3, 1, 2, 4).contiguous().reshape(context, KV_HEADS, DIM)


def verify_shared_chunk(state, shared, query, output, context, mode, layer_id, prepared):
    head = torch.arange(HEADS, device=query.device) // (HEADS // KV_HEADS)
    sbf = state.scales[0].float()[head]
    folded = query.float() * sbf[None, :, :]
    maximum = folded.abs().amax(dim=-1)
    scale = torch.where(maximum > 0, maximum / 127.0, 1.0)
    codes = (folded / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
    q = SimpleNamespace(codes=codes, scales=scale)
    q_error = None
    if prepared is not None:
        emitted = prepared[0]
        want = codes.float() * scale[..., None]
        actual = emitted.codes.float() * emitted.scales[..., None]
        q_error = float((want - actual).norm() / want.norm().clamp_min(1e-12))
        assert torch.isfinite(actual).all().item() and q_error < .01, (layer_id, context, q_error)
    k_codes = _real_codes(state.packed[0], context).view(-1, PAGE, KV_HEADS, DIM)
    v_codes = _real_codes(state.packed[1], context).view(-1, PAGE, KV_HEADS, DIM)
    ones = torch.ones(k_codes.shape[:-1], dtype=torch.float32, device=query.device)
    k = SimpleNamespace(codes=k_codes, scales=ones)
    v = SimpleNamespace(codes=(v_codes.float() * state.scales[1].float()).bfloat16())
    table = shared.table[:, :context // PAGE].contiguous()
    want, flags = reference(q, k, v, table, shared.ones, context, query.dtype, VERIFY_ROWS, mode == "s8")
    rows = torch.tensor([row for start in VERIFY_ROWS for row in range(start, start + 64)],
                        dtype=torch.int64, device=query.device)
    actual = output.index_select(0, rows).float()
    target = want.index_select(0, rows).float()
    error = float((actual - target).norm() / target.norm().clamp_min(1e-12))
    assert actual.isfinite().all() and error < .01, (layer_id, context, mode, error)
    return dict(layer=layer_id, context=context, mode=mode, rows=int(rows.numel()),
                same_precision_l2=error, q_writeback_l2=q_error, reference_rejected=int((~flags.bool().all(dim=1)).sum()))


def dispatch_shared(runtime, state, query, key, value, output, native, context, layer_name):
    assert state.calibrated and state.logical_table is not None and state.page_size == C8_PAGE
    assert query.shape == (QUERY, HEADS, DIM) and output.is_contiguous()
    layer_id = int(layer_name.split(".")[2])
    check = state.shared_verify and layer_id in VERIFY_LAYERS
    if context == QUERY:
        result = native()
        runtime.shared_counts["native_8k"] += 1
        runtime.stats["native_early"] += 1
        if check:
            proof = check_native_prefix(query, key, value, result, DIM ** -0.5)
            runtime.native_full_checks.append(dict(layer=layer_id, **proof))
        return result

    if runtime.shared_kernel is None:
        binaries = {mode: Path("/shared-scalar") / f"shared-{mode}.o" for mode in ("f16", "s8")}
        root = Path("/result") / f"c8-joint-rank{runtime.rank}"
        runtime.shared_kernel = SharedNZPrefill(runtime.modules["resident"], query.device, root, binaries)
    shared = runtime.shared_kernel
    stage_value = context == 2 * QUERY
    if stage_value:
        runtime.shared_layer = layer_name
    else:
        assert runtime.shared_layer == layer_name
    mode = "f16" if stage_value else "s8"
    fused = getattr(state, "fused_rope", None)
    prepared = None
    if fused is None:
        native_q = state.shared_native and query.is_contiguous()
        result = shared.run(query, state.packed, state.scales, context, output, mode,
                            stage_value=stage_value, native_q=native_q)
        runtime.shared_counts["q_fold"] += 1
        runtime.shared_counts["q_native"] += int(native_q)
    else:
        prepared = fused.prepared(context)
        if stage_value:
            shared.prepare_value(state.packed[1], state.scales[1])
        result = shared.attend(state.packed, state.scales, context, output, mode, prepared=prepared, observe=check)
        runtime.shared_counts["q_from_rope"] += 1
    assert result is output
    runtime.shared_counts["v_expand"] += int(stage_value)
    runtime.stats["hybrid_final"] += 1
    runtime.context_binaries[str(context)] = shared.binary_ids[mode]
    runtime.context_calls[str(context)] = runtime.context_calls.get(str(context), 0) + 1
    if check:
        reference_query = query
        if fused is not None:
            assert state.fused_shadow is not None
            reference_query = state.fused_shadow[0].view(CONTEXT, HEADS, DIM)[context - QUERY:context]
        runtime.shared_checks.append(
            verify_shared_chunk(state, shared, reference_query, result, context, mode, layer_id, prepared))
    return result
