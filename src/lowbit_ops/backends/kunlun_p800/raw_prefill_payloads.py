"""Triton-TLE bindings for the XPU3 device functions."""

from pathlib import Path

from triton.experimental import tle

_SOURCE = Path(__file__).parent


@tle.raw.dialect("xpu3", file=str(_SOURCE / "swiglu_raw.xpu"))
def swiglu_rows(source, codes, scales, rows, task, tile_rows):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "rmsnorm_raw.xpu"))
def fused_norm_slots(source, residual, weight, normalized, next_residual, codes,
                     scales, task, rows, tile_rows, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "prepare_query_raw.xpu"))
def prepare_query(source, codes, scales, prepared, task, tokens, token_stride, heads, tile, score_scale):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "prepare_decode_raw.xpu"))
def prepare_page_operand(scores, qs, ks, vs, counts, ready, peaks, masses, task, tile, scale):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "prepare_decode_raw.xpu"))
def prepare_pages_grouped_2(scores, qs, ks, vs, counts, ready, peaks, masses, task, tile, scale):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "prepare_decode_raw.xpu"))
def prepare_pages_grouped_resident_2(scores, qs, ks, vs, counts, ready, peaks, masses, task, tile, scale,
                                      page_stride):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "prepare_decode_raw.xpu"))
def normalize_page_stats(peaks, masses, weights, task):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "prepare_decode_raw.xpu"))
def normalize_packed_page_stats(stats, weights, task):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "head_rmsnorm_raw.xpu"))
def normalize_heads(source, weight, output, task, rows, tile, stride, heads, panel_rows, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "head_rmsnorm_raw.xpu"))
def normalize_heads_decode(source, weight, output, task, rows, tile, stride, heads, panel_rows, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "moe_combine_raw.xpu"))
def combine_expert_routes(down, weights, inverse, output, task, tokens, tile):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "quantize_query_raw.xpu"))
def quantize_query_scalar_pack(source, codes, scales, block, tile):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "quantize_kv_raw.xpu"))
def quantize_paged_kv(source, codes, scales, logical, physical, token_stride,
                      code_page_stride, scale_page_stride):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "quantize_kv_raw.xpu"))
def quantize_paged_kv_head_scales(source, codes, scales, logical, physical, token_stride,
                                  code_page_stride, scale_page_stride):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "read_paged_scales_raw.xpu"))
def read_paged_scales(key, value, k_out, v_out, physical, logical, pages, k_stride, v_stride):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "expand_paged_values_raw.xpu"))
def expand_paged_values(key, value, codes, k_steps, v_steps, v_out, physical, logical,
                        pages, k_stride, v_stride, code_stride):
    ...

@tle.raw.dialect("xpu3", file=str(_SOURCE / "rmsnorm_gather.xpu"))
def fused_norm_gather_pack(source, residual, weight, normalized, next_residual, codes,
                          scales, task, rows, tile_rows, eps):
    ...

@tle.raw.dialect("xpu3", file=str(_SOURCE / "rmsnorm_predicated_offsets.xpu"))
def fused_norm_predicated_offsets(x, residual, weight, y, next_residual, codes,
                                  scales, task, rows, tile_rows, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "head_norm_predicated.xpu"))
def normalize_heads_predicated(x, weight, output, task, rows, tile, stride, heads, panel_rows, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "rmsnorm_prefill_stages.xpu"))
def rmsnorm_bf16_add(x, residual, gamma, normalized, next_residual, codes, scales, task, rows, tile, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "rmsnorm_prefill_stages.xpu"))
def rmsnorm_bf16_no_add(x, residual, gamma, normalized, next_residual, codes, scales, task, rows, tile, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "rmsnorm_prefill_stages.xpu"))
def rmsnorm_int8_no_add(x, residual, gamma, normalized, next_residual, codes, scales, task, rows, tile, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "rmsnorm_residual_pipeline.xpu"))
def norm_residual_pipeline(x, residual, weight, y, next_residual, codes,
                           scales, task, rows, tile, eps):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "prepare_moe_routes.xpu"))
def prepare_moe_routes(ends, tile_ends, tokens, padded_tokens, experts, restore,
                       task, tiles, routes, tiles_per_task):
    ...


@tle.raw.dialect("xpu3", file=str(_SOURCE / "combine_moe_routes_optimized.xpu"))
def combine_optimized(down, weights, inverse, output, task, tokens, tile):
    ...
