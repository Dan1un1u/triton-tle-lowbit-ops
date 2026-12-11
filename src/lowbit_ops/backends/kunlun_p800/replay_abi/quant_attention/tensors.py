"""Contiguous signed 4-bit and 8-bit tensors with one scale per row."""

from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class QuantizedRows:
    codes: torch.Tensor
    scales: torch.Tensor
    width: int
    bits: int
    page_strided: bool = False
    page_transposed: bool = False
    page_head_major: bool = False
    page_scale_head_major: bool = False

    def __post_init__(self):
        if self.bits not in (4, 8) or self.width < 1:
            raise ValueError("use 4 or 8 bits and a positive logical width")
        storage_width = (self.width + 1) // 2 if self.bits == 4 else self.width
        if self.codes.ndim < 2 or self.codes.shape[-1] != storage_width:
            raise ValueError("code tensor must end in the specified storage width")
        dtype = torch.uint8 if self.bits == 4 else torch.int8
        if self.codes.dtype != dtype:
            raise TypeError("codes must use packed uint8 or signed int8")
        if self.scales.shape != self.codes.shape[:-1] or self.scales.dtype != torch.float32:
            raise ValueError("expected one float32 scale per row")
        if self.scales.device != self.codes.device:
            raise ValueError("scales must be colocated with codes")
        if self.page_transposed and (not self.page_strided or self.bits != 8):
            raise ValueError("transposed pages require a page-strided INT8 cache")
        if self.page_head_major and (not self.page_strided or self.page_transposed or self.bits != 8):
            raise ValueError("head-major pages require untransposed page-strided INT8 storage")
        if self.page_scale_head_major and (not self.page_strided or self.bits != 8):
            raise ValueError("head-major scales require page-strided INT8 storage")
        if self.page_strided:
            if self.codes.ndim != 4:
                raise ValueError("page strides require [pages, slots, heads, width] layout")
            _, slots, heads, _ = self.codes.shape
            if self.page_transposed:
                code_strides = (1, storage_width * slots, slots)
            elif self.page_head_major:
                code_strides = (storage_width, slots * storage_width, 1)
            else:
                code_strides = (heads * storage_width, storage_width, 1)
            scale_strides = (1, slots) if self.page_scale_head_major else (heads, 1)
            if (self.codes.stride()[1:] != code_strides
                    or self.scales.stride()[1:] != scale_strides
                    or self.codes.stride(0) < slots * heads * storage_width
                    or self.scales.stride(0) < slots * heads):
                raise ValueError("codes and scales must be contiguous within each page")
        elif not self.codes.is_contiguous() or not self.scales.is_contiguous():
            raise ValueError("codes and scales must be contiguous")


def contiguous_paged_scales(rows: QuantizedRows) -> QuantizedRows:
    if rows.page_scale_head_major:
        return replace(rows, scales=rows.scales.contiguous(), page_scale_head_major=False)
    return rows


def quantize_rows(tensor: torch.Tensor, bits: int = 8) -> QuantizedRows:
    """Symmetrically quantize each last-dimension row and pack INT4 nibbles."""
    if bits not in (4, 8) or tensor.ndim < 2 or tensor.shape[-1] == 0:
        raise ValueError("use 4 or 8 bits and a nonempty last dimension")
    if not tensor.is_floating_point():
        raise TypeError("quantization input must be floating point")
    maximum_code = (1 << (bits - 1)) - 1
    rows = tensor.float()
    maximum = rows.abs().amax(dim=-1)
    scales = torch.where(maximum == 0, 1.0, maximum / maximum_code).contiguous()
    codes = (rows / scales.unsqueeze(-1)).round().clamp(-maximum_code, maximum_code).to(torch.int8)
    width = tensor.shape[-1]
    if bits == 4:
        nibbles = codes.to(torch.uint8).bitwise_and(15)
        if width % 2:
            nibbles = torch.nn.functional.pad(nibbles, (0, 1))
        codes = nibbles[..., ::2].bitwise_or(nibbles[..., 1::2] << 4)
    return QuantizedRows(codes.contiguous(), scales, width, bits)


def unpack_rows(rows: QuantizedRows) -> torch.Tensor:
    """Read signed values in logical order, including odd-width INT4 rows."""
    if rows.bits == 8:
        return rows.codes
    low = rows.codes.bitwise_and(15)
    high = rows.codes >> 4
    nibbles = torch.stack((low, high), dim=-1).flatten(-2)[..., :rows.width]
    return ((nibbles.to(torch.int8) ^ 8) - 8).contiguous()


def dequantize_rows(rows: QuantizedRows) -> torch.Tensor:
    return unpack_rows(rows).float() * rows.scales.unsqueeze(-1)


def attention_shape(q: QuantizedRows, k: QuantizedRows, v: QuantizedRows, causal: bool, query_start: int | None):
    if any(rows.codes.ndim != 4 or rows.page_strided for rows in (q, k, v)):
        raise ValueError("attention tensors must have [batch, heads, tokens, width] layout")
    batch, heads, queries, _ = q.codes.shape
    kb, kv_heads, keys, _ = k.codes.shape
    if batch != kb or v.codes.shape[:3] != k.codes.shape[:3] or q.width != k.width:
        raise ValueError("Q/K must share width and batch, and K/V must share the first three dimensions")
    if min(batch, heads, kv_heads, queries, keys) < 1 or heads % kv_heads:
        raise ValueError("use positive sizes and an integral number of Q heads per KV head")
    if any(rows.codes.device != q.codes.device or rows.bits != q.bits for rows in (k, v)):
        raise ValueError("Q/K/V must use one device and one low-bit format")
    if query_start is not None and not causal:
        raise ValueError("query_start is defined for causal attention")
    query_start = keys - queries if causal and query_start is None else (query_start or 0)
    if causal and (query_start < 0 or query_start + queries > keys):
        raise ValueError("causal query positions must lie inside the key sequence")
    return batch, heads, kv_heads, queries, keys, query_start


def paged_cache_shape(k: QuantizedRows, v: QuantizedRows) -> tuple[int, int, int]:
    if k.page_transposed:
        raise ValueError("only V may use transposed cache pages")
    if k.codes.ndim != 4 or v.codes.shape[:-1] != k.codes.shape[:-1]:
        raise ValueError("paged K/V must share the [pages, page_size, kv_heads] dimensions")
    pages, page_size, heads = k.codes.shape[:-1]
    if min(pages, page_size, heads) < 1 or max(k.width, v.width) > 256:
        raise ValueError("use positive page sizes and head widths at most 256")
    if k.bits != v.bits or k.codes.device != v.codes.device:
        raise ValueError("paged K/V must use the same bit width and device")
    return pages, page_size, heads


def validate_lengths(rows: QuantizedRows, lengths: torch.Tensor | None):
    if lengths is None:
        return
    if (lengths.shape != rows.scales.shape or lengths.dtype != torch.int32
            or lengths.device != rows.codes.device or not lengths.is_contiguous()):
        raise ValueError("lengths must be contiguous int32 with one element per score row")
