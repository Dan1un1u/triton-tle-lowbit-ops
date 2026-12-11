"""Softmax tensor validation and kernel launch selection."""
import math

import torch
import triton

from lowbit_ops.families import family_kernels
from lowbit_ops.quantization.tensors import QuantizedRows, validate_lengths
from .arithmetic import _nr64_seeds


def low_bit_softmax(
    logits: QuantizedRows, *, lengths: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float16, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute standard Softmax directly from low-bit codes and row scales."""
    return _launch_softmax(logits, lengths, output_dtype, out, round_log2=False, legacy_exp15=False)


def log2_softmax(
    logits: QuantizedRows, *, lengths: torch.Tensor | None = None, legacy_exp15: bool = False,
    output_dtype: torch.dtype = torch.float16, out: torch.Tensor | None = None, tiled: bool = False, nr64: bool = False,
) -> torch.Tensor:
    """Normalize rounded log2 weights. NR64 returns dequantized legacy UINT8 probabilities."""
    if nr64 and logits.width >= 65536:
        raise ValueError("NR64 needs a 15-bit weight sum below 2**31")
    return _launch_softmax(logits, lengths, output_dtype, out, round_log2=True, legacy_exp15=legacy_exp15,
                           tiled_log2=tiled, nr64=nr64)


def _launch_softmax(logits, lengths, output_dtype, out, *, round_log2, legacy_exp15, tiled_log2=False, nr64=False):
    validate_lengths(logits, lengths)
    if logits.page_strided:
        raise ValueError("softmax requires contiguous score rows")
    if logits.codes.device.type == "cpu":
        raise ValueError("use an accelerator tensor for the Triton-TLE kernel")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("the output must have FP16, BF16 or FP32 dtype")
    shape = (*logits.scales.shape, logits.width)
    if out is None:
        out = torch.empty(shape, device=logits.codes.device, dtype=output_dtype)
    elif (out.shape != shape or out.dtype != output_dtype or out.device != logits.codes.device
          or not out.is_contiguous()):
        raise ValueError("out must match the requested shape, dtype, device and row-major layout")
    num_rows = math.prod(logits.scales.shape)
    if not num_rows:
        return out
    target = out
    stride = logits.width
    kernels = family_kernels(__package__, logits.codes.device)
    on_npu = logits.codes.device.type == "npu"
    if on_npu:
        # Keep independent NPU program writes on separate output cache lines.
        alignment = 64 // out.element_size()
        stride = triton.cdiv(stride, alignment) * alignment
        if stride != logits.width or out.data_ptr() % 64:
            target = torch.empty((num_rows, stride), device=out.device, dtype=out.dtype)
    resident_npu = (on_npu and target is out and lengths is None and not round_log2
                    and output_dtype == torch.float16 and logits.width in (8192, 32768)
                    and kernels._supports_resident_softmax(logits.codes.device))
    if resident_npu and logits.bits == 8:
        kernels._softmax_resident_int8[(num_rows, 1, 1)](
            logits.codes, logits.scales, out, logits.width, min(logits.width, 16384),
            num_warps=4, multibuffer=False,
        )
        return out
    if resident_npu and logits.bits == 4 and kernels._extract_npu_slice is not None:
        kernels._softmax_resident_int4[(num_rows, 1, 1)](
            logits.codes, logits.scales, out.view(torch.int32), logits.width // 2, 4096,
            num_warps=4, multibuffer=False,
        )
        return out
    if (logits.codes.device.type == "musa" and logits.bits == 8 and logits.width == 32768
            and lengths is None and not round_log2 and output_dtype == torch.float16
            and torch.musa.get_device_name(logits.codes.device) == "MTT S5000"):
        from lowbit_ops.backends.mthreads_s5000.softmax import _s5000_softmax_int8_fp16

        paired_input = logits.codes.data_ptr() % 2 == 0
        paired_output = out.data_ptr() % 4 == 0
        codes = logits.codes.view(torch.int16) if paired_input else logits.codes
        output = out.view(torch.int32) if paired_output else out
        _s5000_softmax_int8_fp16[(num_rows,)](
            codes, logits.scales, output, logits.width, paired_input, paired_output, num_warps=32,
        )
        return out
    wide_npu = (on_npu and logits.bits == 8 and logits.width in (8192, 32768)
                and not round_log2 and lengths is None and output_dtype == torch.float16)
    block_limit = 8192 if wide_npu else (2048 if on_npu else 32768)
    block = min(block_limit, triton.next_power_of_2(stride if nr64 else logits.width))
    length_buffer = logits.scales if lengths is None else lengths
    nr64_by_row = nr64 and on_npu and logits.width >= 32768
    dense_nr64 = nr64_by_row and logits.bits == 8 and logits.width == 32768 and lengths is None
    packed_nr64 = (nr64_by_row and logits.bits == 4 and logits.width == 32768 and lengths is None
                   and kernels._extract_npu_slice is not None)
    if packed_nr64 and target is out and output_dtype == torch.float16:
        kernels._nr64_packed_row[(num_rows, 1, 1)](
            logits.codes, logits.scales, _nr64_seeds(logits.codes.device), out.view(torch.int32),
            logits.width // 2, 8192, num_warps=4, multibuffer=False,
        )
        return out
    if dense_nr64 and target is out and output_dtype == torch.float16:
        if kernels._extract_npu_slice is not None and torch.npu.get_device_name(logits.codes.device) == "Ascend910_9382":
            from lowbit_ops.backends.ascend_910c.softmax_ascend import launch_nr64

            launch_nr64(logits, out)
            return out
        kernel = kernels._nr64_resident_sparse_dispatch if kernels._extract_npu_slice is not None else kernels._nr64_fused_row
        kernel[(num_rows, 1, 1)](
            logits.codes, logits.scales, _nr64_seeds(logits.codes.device), out,
            logits.width, 8192, REUSE_CODES=kernels._extract_npu_slice is not None, num_warps=4, multibuffer=False,
        )
        return out
    cache_weights = wide_npu and logits.width == 32768
    tile = 16384 if cache_weights else (8192 if dense_nr64 else min(block, 2048))
    tiles = triton.cdiv(logits.width, tile)
    use_log2_tiles = nr64 or (tiled_log2 and 1 < tiles <= block_limit)
    launch = {"multibuffer": False} if wide_npu else {}
    if use_log2_tiles or (logits.width > block and not round_log2):
        stats_dtype = torch.int32 if nr64 else torch.float32
        # Each NPU tile owns a separate 64-byte region for each statistic it writes.
        stats_stride = 16 if cache_weights or (on_npu and nr64) else 1
        stats = torch.empty((num_rows, 2, tiles, stats_stride), device=logits.codes.device, dtype=stats_dtype)
        grid = (num_rows * tiles, 1, 1)
        inputs = (logits.codes, logits.scales, length_buffer, target, stats)
        layout = (logits.width, logits.codes.shape[-1], stride, logits.bits == 4, lengths is not None)
        shape_args = (tile, tiles, triton.next_power_of_2(tiles))
        if use_log2_tiles:
            seeds = _nr64_seeds(logits.codes.device) if nr64 else logits.scales
            row_grid = (num_rows, 1, 1)
            for phase in (0, 1, 2):
                if phase == 0 and dense_nr64:
                    kernels._nr64_dense_peak[row_grid](
                        logits.codes, stats, logits.width, tiles, stats_stride, num_warps=4, multibuffer=False,
                    )
                    continue
                kernels._log2_softmax_tiled[grid](
                    *inputs, seeds, *layout, legacy_exp15, *shape_args, stats_stride, phase, nr64, nr64_by_row,
                    num_warps=4,
                )
                if nr64_by_row and phase < 2:
                    kernels._nr64_row_reduce[row_grid](
                        stats, seeds, tiles, shape_args[2], stats_stride, phase == 1, num_warps=4,
                    )
        else:
            for save_stats in (True, False):
                kernels._softmax_tiled[grid](*inputs, *layout, *shape_args, save_stats, stats_stride, cache_weights,
                                     num_warps=4, **launch)
    else:
        warps = 8 if block >= 4096 else 4
        if wide_npu:
            warps = 4
        if logits.codes.device.type == "cuda" and logits.bits == 8 and block == 32768:
            warps = 16
        kernels._softmax[(num_rows, 1, 1)](
            logits.codes, logits.scales, length_buffer, target, logits.width, logits.codes.shape[-1], stride,
            logits.bits == 4, lengths is not None, round_log2, legacy_exp15, block, num_warps=warps, **launch,
        )
    if target is not out:
        out.view(num_rows, logits.width).copy_(target[:, :logits.width])
    return out
