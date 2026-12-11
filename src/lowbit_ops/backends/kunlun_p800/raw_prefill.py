"""Optional XPU3 vector kernels for the shared BF16 and INT8 prefill interfaces."""

from functools import cache
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from portable.triton_load import is_kunlun_backend
from quant_attention.tensors import QuantizedRows


@cache
def raw_prefill_available():
    # FlagTree's XPU raw compiler loads llvm-link from its packaged LLVM tree.
    linker = Path(triton.__file__).parent / "backends" / "xpu" / "llvm19" / "bin" / "llvm-link"
    if not linker.is_file() or not os.access(linker, os.X_OK) or not is_kunlun_backend():
        return False
    if triton.runtime.driver.active.get_current_target().arch != 3:
        return False
    try:
        from triton.experimental.tle import raw
    except ImportError:
        return False
    return hasattr(raw, "dialect") and hasattr(raw, "call")


@cache
def _raw_kernels():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def swiglu(source, codes, scales, ROWS: tl.constexpr, TILE: tl.constexpr):
        tle.raw.call(raw_prefill_payloads.swiglu_rows,
                     (source, codes, scales, tl.full((), ROWS, tl.int32),
                      tl.program_id(0), tl.full((), TILE, tl.int32)))

    @triton.jit
    def rmsnorm(source, residual, weight, normalized, next_residual, codes, scales,
                ROWS: tl.constexpr, TILE: tl.constexpr, EPS: tl.constexpr):
        tle.raw.call(raw_prefill_payloads.fused_norm_slots,
                     (source, residual, weight, normalized, next_residual, codes, scales,
                      tl.program_id(0), tl.full((), ROWS, tl.int32), tl.full((), TILE, tl.int32),
                      tl.full((), EPS, tl.float32)))

    @triton.jit
    def prepare_prefill_query(source, codes, scales, folded, TOKENS: tl.constexpr, STRIDE: tl.constexpr,
                              HEADS: tl.constexpr, TILE: tl.constexpr, SCALE: tl.constexpr):
        tle.raw.call(raw_prefill_payloads.prepare_query, (
            source, codes, scales, folded, tl.program_id(0), tl.full((), TOKENS, tl.int32),
            tl.full((), STRIDE, tl.int32), tl.full((), HEADS, tl.int32),
            tl.full((), TILE, tl.int32), tl.full((), SCALE, tl.float32),
        ))

    @triton.jit
    def prefill_head_norm(source, weight, output, ROWS: tl.constexpr, TILE: tl.constexpr,
                          STRIDE: tl.constexpr, HEADS: tl.constexpr, PANEL: tl.constexpr, EPS: tl.constexpr,
                          ROUND_UNIT: tl.constexpr = False, PREDICATED: tl.constexpr = False):
        arguments = (
            source, weight, output, tl.program_id(0), tl.full((), ROWS, tl.int32),
            tl.full((), TILE, tl.int32), tl.full((), STRIDE, tl.int32), tl.full((), HEADS, tl.int32),
            tl.full((), PANEL, tl.int32), tl.full((), EPS, tl.float32),
        )
        if ROUND_UNIT:
            tle.raw.call(raw_prefill_payloads.normalize_heads_decode, arguments)
        elif PREDICATED:
            tle.raw.call(raw_prefill_payloads.normalize_heads_predicated, arguments)
        else:
            tle.raw.call(raw_prefill_payloads.normalize_heads, arguments)

    return swiglu, rmsnorm, prepare_prefill_query, prefill_head_norm


def try_swiglu_int8(preactivation, *, allow_sdnn_half_tile=False):
    """Encode packed expert rows with the XPU3 vector path when supported."""
    if preactivation.ndim != 2:
        return None
    rows, columns = preactivation.shape
    enable_sdnn = os.environ.get("FLAGOS_P800_PREFILL_SWIGLU_SDNN") == "1"
    row_multiple = 64 if enable_sdnn and allow_sdnn_half_tile else 128
    if (preactivation.device.type != "cuda" or preactivation.dtype != torch.bfloat16
            or columns != 1536 or rows < 32768 or rows % row_multiple
            or not preactivation.is_contiguous() or preactivation.data_ptr() % 64
            or not raw_prefill_available()):
        return None

    if enable_sdnn:
        from p800_sdnn_swiglu import swiglu_int8

        return swiglu_int8(preactivation)
    kernel, _, _, _ = _raw_kernels()
    codes = torch.empty((rows, columns // 2), device=preactivation.device, dtype=torch.int8)
    scales = torch.empty(rows, device=preactivation.device, dtype=torch.float32)
    tile = 512
    kernel[(triton.cdiv(rows, tile),)](
        preactivation, codes, scales, rows, tile, enable_fp_fusion=False,
    )
    return codes, scales


@cache
def _gather_norm_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def rmsnorm_gather(x, residual, weight, y, next_residual, codes, scales,
                       ROWS: tl.constexpr, TILE: tl.constexpr, EPS: tl.constexpr,
                       PREDICATED: tl.constexpr, RESIDUAL_PIPELINE: tl.constexpr = False):
        arguments = (
            x, residual, weight, y, next_residual, codes, scales, tl.program_id(0),
            tl.full((), ROWS, tl.int32), tl.full((), TILE, tl.int32), tl.full((), EPS, tl.float32),
        )
        if RESIDUAL_PIPELINE:
            tle.raw.call(raw_prefill_payloads.norm_residual_pipeline, arguments)
        elif PREDICATED:
            tle.raw.call(raw_prefill_payloads.fused_norm_predicated_offsets, arguments)
        else:
            tle.raw.call(raw_prefill_payloads.fused_norm_gather_pack, arguments)

    return rmsnorm_gather


PREFILL_GATHER_NORM_CALLS = 0
PREFILL_PREDICATED_NORM_CALLS = 0
PREFILL_RESIDUAL_PIPELINE_CALLS = 0
PREFILL_MIXED_SMEM_NORM_CALLS = 0
PREFILL_GUARDED_NORM_CALLS = 0
PREFILL_SCHEDULED_NORM = False
PREFILL_SCHEDULED_NORM_CALLS = 0
PREFILL_SRAM_NORM_CODES = False
PREFILL_SRAM_NORM_CODE_CALLS = 0
PREFILL_PREDICATED_HEAD_NORM_CALLS = 0


def try_rmsnorm_int8(value, residual, gamma, eps):
    """Return the shared normalized, residual, and quantized outputs."""
    if value.shape == (1, 2048) and os.environ.get("FLAGOS_P800_DECODE_PACKED_RMSNORM") == "1":
        from .decode_rmsnorm import try_decode_rmsnorm_int8

        return try_decode_rmsnorm_int8(value, residual, gamma, eps)
    if (residual is None or value.device.type != "cuda" or value.shape != (8192, 2048)
            or residual.shape != value.shape or gamma.shape != (2048,)
            or any(t.dtype != torch.bfloat16 or t.device != value.device
                   or not t.is_contiguous() or t.data_ptr() % 64
                   for t in (value, residual, gamma))
            or not raw_prefill_available()):
        return None

    global PREFILL_GATHER_NORM_CALLS, PREFILL_PREDICATED_NORM_CALLS, PREFILL_RESIDUAL_PIPELINE_CALLS
    global PREFILL_MIXED_SMEM_NORM_CALLS, PREFILL_GUARDED_NORM_CALLS
    global PREFILL_SCHEDULED_NORM_CALLS, PREFILL_SRAM_NORM_CODE_CALLS
    specializing = os.environ.get("FLAGOS_P800_PREFILL_RMSNORM_GATHER") == "1"
    options = {}
    residual_pipeline = False
    if specializing:
        kernel = _gather_norm_kernel()
        predicated = os.environ.get("FLAGOS_P800_PREFILL_RMSNORM_PREDICATED") == "1"
        residual_pipeline = predicated and os.environ.get("FLAGOS_P800_PREFILL_RESIDUAL_PIPELINE") == "1"
        options["PREDICATED"] = predicated
        options["RESIDUAL_PIPELINE"] = residual_pipeline
        PREFILL_GATHER_NORM_CALLS += 1
        PREFILL_PREDICATED_NORM_CALLS += int(predicated)
    else:
        _, kernel, _, _ = _raw_kernels()
    normalized = torch.empty_like(value)
    next_residual = torch.empty_like(residual)
    codes = torch.empty(value.shape, device=value.device, dtype=torch.int8)
    scales = torch.empty(value.shape[0], device=value.device, dtype=torch.float32)
    tile = 64 if residual_pipeline else 128
    use_mixed_smem = residual_pipeline and os.environ.get("FLAGOS_P800_PREFILL_MIXED_SMEM_NORM") == "1"
    grid = (value.shape[0] // tile,)
    if use_mixed_smem:
        if os.environ.get("FLAGOS_P800_PREFILL_MIXED_GUARDED") == "1":
            from .rmsnorm_mixed_guarded import lm_scheduled_norm, mixed_guarded_norm

            if PREFILL_SCHEDULED_NORM:
                tile = 683
                grid = (triton.cdiv(value.shape[0], tile),)
                if PREFILL_SRAM_NORM_CODES:
                    from .rmsnorm_mixed_guarded import sram_code_scheduled_norm

                    norm = sram_code_scheduled_norm
                    PREFILL_SRAM_NORM_CODE_CALLS += 1
                else:
                    norm = lm_scheduled_norm
                PREFILL_SCHEDULED_NORM_CALLS += 1
            else:
                norm = mixed_guarded_norm
            PREFILL_GUARDED_NORM_CALLS += 1
        else:
            from .rmsnorm_mixed_quant_smem import mixed_quant_smem_norm as norm

        norm[grid](
            value, residual, gamma, normalized, next_residual, scales, codes, scales,
            value.shape[0], tile, eps, 0, enable_fp_fusion=False,
        )
        PREFILL_MIXED_SMEM_NORM_CALLS += 1
    else:
        kernel[grid](
            value, residual, gamma, normalized, next_residual, codes, scales,
            value.shape[0], tile, eps, enable_fp_fusion=False, **options,
        )
        PREFILL_RESIDUAL_PIPELINE_CALLS += int(residual_pipeline)
    return normalized, next_residual, (codes, scales)


@cache
def _prefill_query_pack_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def pack_prefill_query(source, codes, scales, TILE: tl.constexpr):
        tle.raw.call(raw_prefill_payloads.quantize_query_scalar_pack, (
            source, codes, scales, tl.program_id(0), tl.full((), TILE, tl.int32),
        ))

    return pack_prefill_query


def try_prefill_query_pack(query):
    """Produce canonical per-token, per-head Q codes and FP32 steps."""
    if (query.device.type != "cuda" or query.dtype != torch.bfloat16
            or query.shape != (8192, 32, 128) or not raw_prefill_available()):
        return None

    source = query.contiguous()
    if source.data_ptr() % 64:
        return None

    codes = torch.empty(query.shape, device=query.device, dtype=torch.int8)
    scales = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
    tile = 512
    _prefill_query_pack_kernel()[(query.shape[0] * query.shape[1] // tile,)](
        source, codes, scales, tile, enable_fp_fusion=False,
    )
    return QuantizedRows(codes, scales, query.shape[-1], 8)


@cache
def _prefill_kv_pack_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def pack_prefill_kv(source, codes, scales, slots, TOKEN_STRIDE: tl.constexpr,
                        CODE_PAGE_STRIDE: tl.constexpr, SCALE_PAGE_STRIDE: tl.constexpr,
                        HEAD_MAJOR_SCALES: tl.constexpr):
        logical = tl.program_id(0)
        physical = (tl.load(slots + logical * 128) // 128).to(tl.int32)
        operands = (source, codes, scales, logical, physical, tl.full((), TOKEN_STRIDE, tl.int32),
                    tl.full((), CODE_PAGE_STRIDE, tl.int32), tl.full((), SCALE_PAGE_STRIDE, tl.int32))
        if HEAD_MAJOR_SCALES:
            tle.raw.call(raw_prefill_payloads.quantize_paged_kv_head_scales, operands)
        else:
            tle.raw.call(raw_prefill_payloads.quantize_paged_kv, operands)

    return pack_prefill_kv


def try_prefill_complete_kv_pack(key, value, k_cache, v_cache, slots):
    """Write validated complete 128-token pages with canonical INT8 codes."""
    writes = ((key, k_cache), (value, v_cache))
    if not raw_prefill_available() or any(
            source.shape != (8192, 4, 128) or source.dtype != torch.bfloat16
            or source.stride(1) != 128 or source.stride(0) % 32 or source.data_ptr() % 64
            or cache.codes.data_ptr() % 64 or cache.codes.stride(0) % 64 or cache.scales.data_ptr() % 4
            for source, cache in writes):
        return False

    kernel = _prefill_kv_pack_kernel()
    for source, cache in writes:
        kernel[(source.shape[0] // 128,)](
            source, cache.codes, cache.scales, slots, source.stride(0),
            cache.codes.stride(0), cache.scales.stride(0), cache.page_scale_head_major,
            enable_fp_fusion=False,
        )
    return True


@triton.jit
def _read_prefill_kv_scales(
    page_ids, k_scales, v_scales, k_target, v_target,
    PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr, HEADS: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr, V_PAGE_STRIDE: tl.constexpr,
):
    logical = tl.program_id(0)
    physical = tl.load(page_ids + logical).to(tl.int64)
    row = tl.arange(0, PAGE_SIZE * HEADS)
    head = row // PAGE_SIZE
    token = row % PAGE_SIZE
    k_values = tl.load(k_scales + physical * K_PAGE_STRIDE + row)
    v_values = tl.load(v_scales + physical * V_PAGE_STRIDE + row)
    tl.store(k_target + (head * PAGES + logical) * PAGE_SIZE + token, k_values)
    tl.store(v_target + (logical * PAGE_SIZE + token) * HEADS + head, v_values)


def gather_prefill_kv_scales(k_cache, v_cache, page_ids, *, native=False):
    """Read the active KV pages in the layouts used by INT8 QK and BF16 PV."""
    page_size, heads = k_cache.scales.shape[1:]
    pages = page_ids.numel()
    if k_cache.page_scale_head_major and v_cache.page_scale_head_major:
        if native:
            return gather_prefill_kv_scales_native(k_cache, v_cache, page_ids)
        device = k_cache.scales.device
        k_steps = torch.empty((heads, pages * page_size), dtype=torch.float32, device=device)
        v_steps = torch.empty((pages, page_size, heads), dtype=torch.float32, device=device)
        _read_prefill_kv_scales[(pages,)](
            page_ids, k_cache.scales, v_cache.scales, k_steps, v_steps,
            pages, page_size, heads, k_cache.scales.stride(0), v_cache.scales.stride(0),
            num_warps=4,
        )
        return k_steps, v_steps
    k_steps = k_cache.scales.index_select(0, page_ids).reshape(-1, heads).transpose(0, 1).contiguous()
    v_steps = v_cache.scales.index_select(0, page_ids)
    return k_steps, v_steps


@cache
def _prefill_native_scale_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def read_scales(ids, key, value, k_steps, v_steps, PAGES: tl.constexpr,
                    K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr):
        page = tl.program_id(0)
        physical = tl.load(ids + page).to(tl.int32)
        tle.raw.call(raw_prefill_payloads.read_paged_scales, (
            key, value, k_steps, v_steps, physical, page, tl.full((), PAGES, tl.int32),
            tl.full((), K_STRIDE, tl.int32), tl.full((), V_STRIDE, tl.int32),
        ))

    return read_scales


def gather_prefill_kv_scales_native(k_cache, v_cache, page_ids):
    """Read one active page per cluster using contiguous page DMA transfers."""
    pages = page_ids.numel()
    _, page_size, heads = k_cache.scales.shape
    device = k_cache.scales.device
    k_steps = torch.empty((heads, pages * page_size), dtype=torch.float32, device=device)
    v_steps = torch.empty((pages, page_size, heads), dtype=torch.float32, device=device)
    _prefill_native_scale_kernel()[(pages,)](
        page_ids, k_cache.scales, v_cache.scales, k_steps, v_steps,
        pages, k_cache.scales.stride(0), v_cache.scales.stride(0), enable_fp_fusion=False,
    )
    return k_steps, v_steps



@cache
def _prefill_native_value_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def expand_paged_values_kernel(ids, key, value, codes, k_steps, v_steps, v_out, PAGES: tl.constexpr,
                            K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr, C_STRIDE: tl.constexpr):
        logical = tl.program_id(0)
        physical = tl.load(ids + logical).to(tl.int32)
        tle.raw.call(raw_prefill_payloads.expand_paged_values, (
            key, value, codes, k_steps, v_steps, v_out, physical, logical, tl.full((), PAGES, tl.int32),
            tl.full((), K_STRIDE, tl.int32), tl.full((), V_STRIDE, tl.int32), tl.full((), C_STRIDE, tl.int32),
        ))

    return expand_paged_values_kernel


def expand_prefill_kv_values(k_cache, v_cache, page_ids):
    pages = page_ids.numel()
    _, page_size, heads, dim = v_cache.codes.shape
    device = k_cache.scales.device
    k_steps = torch.empty((heads, pages * page_size), dtype=torch.float32, device=device)
    v_steps = torch.empty((pages, page_size, heads), dtype=torch.float32, device=device)
    values = torch.empty((heads, pages * page_size, dim), dtype=torch.bfloat16, device=device)
    _prefill_native_value_kernel()[(pages,)](
        page_ids, k_cache.scales, v_cache.scales, v_cache.codes, k_steps, v_steps, values,
        pages, k_cache.scales.stride(0), v_cache.scales.stride(0), v_cache.codes.stride(0) // 4,
        enable_fp_fusion=False,
    )
    return k_steps, v_steps, values



def try_prefill_query(value, score_scale):
    """Return canonical INT8 Q and the head-major FP16 operand for floating QK."""
    if (value.device.type != "cuda" or value.dtype != torch.bfloat16
            or value.shape != (8192, 32, 128) or value.stride()[1:] != (128, 1)
            or value.stride(0) < 4096 or value.stride(0) % 32 or value.data_ptr() % 64
            or not raw_prefill_available()):
        return None

    tokens, heads, width = value.shape
    codes = torch.empty(value.shape, dtype=torch.int8, device=value.device)
    scales = torch.empty((tokens, heads), dtype=torch.float32, device=value.device)
    folded = torch.empty((heads, tokens, width), dtype=torch.float16, device=value.device)
    _, _, kernel, _ = _raw_kernels()
    tile = 512
    kernel[(tokens * heads // tile,)](
        value, codes, scales, folded, tokens, value.stride(0), heads, tile, score_scale,
        enable_fp_fusion=False,
    )
    return QuantizedRows(codes, scales, width, 8), folded


def try_prefill_head_rmsnorm(value, gamma, eps):
    """Normalize BF16 Q or K with the shared XPU path's FP32 gamma multiply."""
    return _try_head_rmsnorm(value, gamma, eps, tokens=8192)


def try_decode_head_rmsnorm(value, gamma, eps):
    """Normalize one token's heads with the BF16 unit and output rounding."""
    return _try_head_rmsnorm(value, gamma, eps, tokens=1)


def _try_head_rmsnorm(value, gamma, eps, *, tokens):
    if (value.device.type != "cuda" or value.dtype != torch.bfloat16
            or value.shape not in ((tokens, 32, 128), (tokens, 4, 128))
            or value.stride()[1:] != (128, 1) or value.data_ptr() % 64
            or gamma.device != value.device or gamma.dtype != value.dtype
            or gamma.shape != (128,) or not gamma.is_contiguous() or gamma.data_ptr() % 64
            or not raw_prefill_available()):
        return None

    tokens, heads, width = value.shape
    stride = value.stride(0)
    if stride < heads * width or stride % 32:
        return None
    rows = tokens * heads
    decode = tokens == 1
    if not decode and os.environ.get("FLAGOS_P800_PREFILL_HEAD_NORM_PIPELINE") == "1":
        from .p800_head_norm_pipeline import prefill_head_pipeline

        tile = 8192 if heads == 32 else 4096
        result = torch.empty(value.shape, dtype=value.dtype, device=value.device)
        prefill_head_pipeline[(rows // tile,)](
            value, gamma, result, rows, tile, stride, heads, min(heads, 8), eps,
            enable_fp_fusion=False,
        )
        return result
    _, _, _, kernel = _raw_kernels()
    global PREFILL_PREDICATED_HEAD_NORM_CALLS
    predicated = not decode and os.environ.get("FLAGOS_P800_PREFILL_HEAD_NORM_PREDICATED") == "1"
    PREFILL_PREDICATED_HEAD_NORM_CALLS += int(predicated)
    tile, panel = (heads, 1) if decode else (512, min(heads, 8))
    out = torch.empty(value.shape, dtype=value.dtype, device=value.device)
    kernel[(rows // tile,)](
        value, gamma, out, rows, tile, stride, heads, panel, eps,
        ROUND_UNIT=decode, PREDICATED=predicated, enable_fp_fusion=False,
    )
    return out


@cache
def _route_combine_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def combine_routes(down, weights, inverse, output, TOKENS: tl.constexpr, TILE: tl.constexpr,
                       OPTIMIZED: tl.constexpr = False):
        args = (
            down, weights, inverse, output, tl.program_id(0),
            tl.full((), TOKENS, tl.int32), tl.full((), TILE, tl.int32),
        )
        if OPTIMIZED:
            tle.raw.call(raw_prefill_payloads.combine_optimized, args)
        else:
            tle.raw.call(raw_prefill_payloads.combine_expert_routes, args)

    return combine_routes


PREFILL_OPTIMIZED_COMBINE_CALLS = 0


def try_combine_expert_routes(down, weights, inverse):
    """Merge padded Qwen3 expert rows directly into the BF16 token output."""
    global PREFILL_OPTIMIZED_COMBINE_CALLS
    if (inverse is None or down.device.type != "cuda" or down.dtype != torch.bfloat16
            or down.ndim != 2 or down.shape[1] != 2048 or down.shape[0] < 8192 * 8
            or down.shape[0] >= 1 << 20 or weights.shape != (8192, 8)
            or weights.dtype != torch.float32 or inverse.shape != (8192 * 8,)
            or inverse.dtype != torch.int32 or any(t.device != down.device or not t.is_contiguous()
                or t.data_ptr() % 64 for t in (down, weights, inverse)) or not raw_prefill_available()):
        return None
    tokens = weights.shape[0]
    output = torch.empty((tokens, down.shape[1]), device=down.device, dtype=down.dtype)
    optimized = os.environ.get("FLAGOS_P800_PREFILL_OPTIMIZED_COMBINE") == "1"
    tile = 64 if optimized else 64
    _route_combine_kernel()[(tokens // tile,)](
        down, weights, inverse, output, tokens, tile, OPTIMIZED=optimized, enable_fp_fusion=False,
    )
    PREFILL_OPTIMIZED_COMBINE_CALLS += int(optimized)
    return output
