"""W8A8 Prefill expert paths, with the Qwen3 TP=2 input contract."""

from qwen3_int8 import t150_moe as tm
from qwen3_int8.int8_gemm import expert_row_tiles
from portable.swiglu import swiglu_int8
import torch
import mlp_kernels as mk


GATE_WARPS = 8

VARIANTS = (
    "wide",
    "square",
    "dual",
    "dual_wide",
    "dual_fan",
    "dual_span",
    "dual_flow",
    "dual_plan",
    "dual_square",
    "dual_count",
    "dual_atomic",
)


def project_down(layer, hidden, scale, routes, counts, dtype, variant, plan=None):
    if variant == "dual":
        offsets = expert_row_tiles(counts, block_m=128)
        return tm.blocked_expert_gemm(
            hidden,
            layer.w2_weight,
            scale,
            layer.w2_weight_scale,
            offsets,
            output_dtype=dtype,
            block_shape=tm.PREFILL_DOWN_BLOCK_SHAPE,
            num_stages=1,
            output_routes=routes,
            read_full_tiles=True,
        )
    if variant in (
        "dual_span",
        "dual_flow",
        "dual_plan",
        "dual_square",
        "dual_count",
        "dual_atomic",
    ):
        import down_store

        if variant == "dual_square":
            return down_store.launch(
                layer, hidden, scale, routes, counts, 256, 256, 64, 16, 2, plan=plan
            )
        return down_store.launch(layer, hidden, scale, routes, counts, plan=plan)
    if variant in ("wide", "dual_wide", "dual_fan"):
        shape, stages, short = (128, 256, 64), 1, 64
    elif variant == "square":
        shape, stages, short = (256, 256, 64), 2, 128
    else:
        raise ValueError(variant)
    offsets = expert_row_tiles(counts, block_m=shape[0])
    return tm.blocked_expert_gemm(
        hidden,
        layer.w2_weight,
        scale,
        layer.w2_weight_scale,
        offsets,
        output_dtype=dtype,
        block_shape=shape,
        num_stages=stages,
        num_warps=8,
        output_routes=routes,
        read_full_tiles=True,
        direct_tile_lookup=True,
        short_m=short,
    )


def activation(layer, xs, scales, counts, dtype, variant, plan=None, gate_mode=0):
    if variant.startswith("dual"):
        return mk.twin_launch(
            xs,
            scales,
            counts,
            (layer.w13_weight, layer.w13_weight_scale),
            3,
            256,
            128,
            GATE_WARPS,
            2,
            plan=plan,
            precise=gate_mode,
        )
    offsets = expert_row_tiles(counts, block_m=tm.PREFILL_GATE_BLOCK_SHAPE[0])
    gate = tm.blocked_expert_gemm(
        xs,
        layer.w13_weight,
        scales,
        layer.w13_weight_scale,
        offsets,
        output_dtype=dtype,
        block_shape=tm.PREFILL_GATE_BLOCK_SHAPE,
        num_stages=tm.PREFILL_GATE_STAGES,
        num_warps=tm.PREFILL_GATE_WARPS,
        read_full_tiles=True,
        direct_tile_lookup=True,
        short_m=128,
    )
    return swiglu_int8(gate)


def products(
    layer,
    codes,
    scales,
    ids,
    route_indices,
    dtype,
    variant,
    *,
    debug=False,
    gate_mode=0,
    striped=False,
    columns=False,
):
    if (
        codes.shape != (8192, 2048)
        or ids.shape != (8192, 8)
        or ids.dtype != torch.int32
        or layer.w13_weight.shape != (128, 768, 2048)
        or layer.w2_weight.shape != (128, 2048, 384)
        or dtype != torch.bfloat16
        or not all(
            x.is_contiguous() and x.dtype == torch.int8
            for x in (codes, layer.w13_weight, layer.w2_weight)
        )
    ):
        raise ValueError("unsupported MoE specialization")
    gp = dp = None
    if variant in ("dual_plan", "dual_square", "dual_count", "dual_atomic"):
        import order

        atomic = variant == "dual_atomic"
        plans = variant != "dual_count"
        inverse, routes, counts, meta = order.sort(
            ids,
            1024 if atomic else 256,
            4 if atomic else 1,
            not atomic,
            1,
            plans,
            shared=variant == "dual_square",
        )
        if plans:
            gp, dp = meta
    else:
        inverse, routes, counts, _ = route_indices(ids, layer.global_num_experts)
    routes = routes.reshape(-1).contiguous()
    if variant in (
        "dual_fan",
        "dual_flow",
        "dual_plan",
        "dual_square",
        "dual_count",
        "dual_atomic",
    ):
        import fanout

        xs, s = fanout.expand(codes, scales, inverse, 1, 512, 1)
    else:
        xs, s = tm.expand_expert_input(codes, scales, routes, 8)
    hidden, scale = activation(
        layer, xs, s, counts, dtype, variant, plan=gp, gate_mode=gate_mode
    )
    if columns:
        import tp_concurrent

        assert not striped and variant == "dual_square" and dp is not None
        out = tp_concurrent.Partials(
            (hidden, layer.w2_weight, scale, layer.w2_weight_scale, routes, *dp)
        )
    elif striped:
        import stripe

        assert variant == "dual_square" and dp is not None
        out = stripe.project(layer, hidden, scale, routes, dp, 256, 6)
    else:
        out = project_down(
            layer, hidden, scale, routes, counts, dtype, variant, plan=dp
        )
    if debug:
        return inverse, routes, counts, xs, s, hidden, scale, out
    return out
