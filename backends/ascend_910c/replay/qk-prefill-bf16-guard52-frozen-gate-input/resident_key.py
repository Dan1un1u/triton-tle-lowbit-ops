"""Hold the Cube-ready K codes and scales for the lifetime of each cache page."""
from dataclasses import dataclass
from math import prod

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from quant_attention import cache
from write_joint import _dense_start, _dense_write, _single_row


@dataclass
class ResidentKey:
    """Experimental cache view with contiguous [page, head, slot, width] storage."""
    packed_codes: torch.Tensor
    packed_scales: torch.Tensor
    words: torch.Tensor
    width: int = 128
    bits: int = 8

    @property
    def codes(self):
        return self.packed_codes.transpose(1, 2)

    @property
    def scales(self):
        return self.packed_scales.transpose(1, 2)

    @classmethod
    def from_reserved(cls, storage):
        assert storage.is_contiguous() and storage.shape[1:] == (128, 2, 128)
        assert storage.dtype in (torch.float16, torch.bfloat16)
        pages = storage.shape[0]
        shape = (pages, 2, 128)
        rows = prod(shape)
        raw = storage.view(torch.uint8).flatten()
        scale_start = rows * 128
        words_start = scale_start + rows * 4
        assert words_start + rows * 8 <= raw.numel()
        return cls(raw[:scale_start].view(torch.int8).view(*shape, 128),
                   raw[scale_start:words_start].view(torch.float32).view(*shape),
                   raw[words_start:words_start + rows * 8].view(torch.int32))

    def verify_or_initialize(self, canonical, *, initialize=False, start=0):
        layout_codes = canonical.codes.cpu().transpose(1, 2).contiguous()
        layout_scales = canonical.scales.cpu().transpose(1, 2).contiguous()
        bits = (layout_scales * (1.0 / 64)).view(torch.int32).bitwise_and(-8192)
        words = torch.stack((bits, torch.zeros_like(bits)), dim=-1).reshape(-1)
        end = start + layout_codes.shape[0]
        words_per_page = self.words.numel() // self.packed_codes.shape[0]
        for resident, expected in ((self.packed_codes[start:end], layout_codes),
                                   (self.packed_scales[start:end], layout_scales),
                                   (self.words[start * words_per_page:end * words_per_page], words)):
            if initialize:
                resident.copy_(expected)
            else:
                assert torch.equal(resident.cpu(), expected), (resident.dtype, resident.shape)


@triton.jit
def _store_k(kc, ks, words, row, values, scale):
    cols = tl.arange(0, 128)
    tl.store(kc + row[:, None] * 128 + cols[None, :], values)
    tl.store(ks + row, scale)
    encoded = (scale * (1.0 / 64)).to(tl.int32, bitcast=True) & -8192
    packed = tl.join(encoded, tl.full(encoded.shape, 0, tl.int32))
    tl.store(words + 2 * row[:, None] + tl.arange(0, 2)[None, :], packed)


@triton.jit
def _key_tile(k, kc, ks, words, first, slot, HEAD,
              TS: tl.constexpr, HS: tl.constexpr, TOKENS: tl.constexpr):
    lanes = tl.arange(0, TOKENS)
    cols = tl.arange(0, 128)
    offset = (first + lanes).to(tl.int64) * TS + HEAD * HS
    raw = tle.load(k + offset[:, None] + cols[None, :], is_async=False).to(tl.float32)
    maximum = tl.max(tl.abs(raw), axis=1)
    scale = tl.where(maximum > 0.0, tl.div_rn(maximum, 127.0), 1.0)
    bounded = tl.minimum(tl.maximum(tl.div_rn(raw, scale[:, None]), -127.0), 127.0)
    codes = ((bounded + 12582912.0) - 12582912.0).to(tl.int8)
    row = (slot.to(tl.int64) // 128 * 2 + HEAD) * 128 + slot % 128 + lanes
    _store_k(kc, ks, words, row, codes, scale)


@triton.jit
def _key_row(k, kc, ks, words, token, slot, head, TS: tl.constexpr, HS: tl.constexpr):
    cols = tl.arange(0, 128)
    raw = tle.load(k + token.to(tl.int64) * TS + head * HS + cols, is_async=False).to(tl.float32)
    maximum = tl.max(tl.abs(raw), axis=0)
    scale_rn = tl.max(tl.div_rn(tl.abs(raw), 127.0), axis=0)
    scale = tl.where(maximum > 0.0, scale_rn, 1.0)
    codes = cache._round_and_clamp(raw, scale, 127.0)
    row = (slot.to(tl.int64) // 128 * 2 + head) * 128 + slot % 128
    tl.store(kc + row * 128 + cols, codes)
    tl.store(ks + row, scale)
    encoded = (scale * (1.0 / 64)).to(tl.int32, bitcast=True) & -8192
    tl.store(words + 2 * row + tl.arange(0, 2), tl.where(tl.arange(0, 2) == 0, encoded, 0))


@triton.jit
def write_resident_kv(
    k, v, slots, value_scales, kc, ks, words, vc, vs,
    K_TS: tl.constexpr, K_HS: tl.constexpr, V_TS: tl.constexpr, V_HS: tl.constexpr,
    V_CS: tl.constexpr, V_SS: tl.constexpr, CAPACITY: tl.constexpr, TOKENS: tl.constexpr,
):
    tile = tl.program_id(0)
    first = tile * TOKENS
    first_slot, dense = _dense_start(slots, tile, CAPACITY, TOKENS)
    if dense:
        _key_tile(k, kc, ks, words, first, first_slot, 0, K_TS, K_HS, TOKENS)
        _key_tile(k, kc, ks, words, first, first_slot, 1, K_TS, K_HS, TOKENS)
        _dense_write(v, vc, vs, value_scales, 2 * first, first_slot,
                     V_TS, V_HS, V_CS, V_SS, TOKENS * 2, True, True, False)
    else:
        for token in range(first, first + TOKENS):
            slot = tl.load(slots + token)
            if (slot >= 0) & (slot < CAPACITY):
                for head in tl.static_range(2):
                    _key_row(k, kc, ks, words, token, slot, head, K_TS, K_HS)
                    _single_row(v, vc, vs, value_scales, 2 * token + head, slot,
                                V_TS, V_HS, V_CS, V_SS, CAPACITY, True)


def append(quantize, q, k, v, slots, key, value, *, value_head_scales, tokens=16, writer=None):
    pages, page_size, heads = cache._validate_cache_write(k, v, slots, key, value)
    cache._validate_source(q)
    cache._validate_value_head_scales(value_head_scales, heads, q.device)
    assert isinstance(key, ResidentKey) and value.bits == 8
    assert k.shape == v.shape == (8192, 2, 128) and q.shape == (8192, 16, 128)
    assert page_size == 128
    quantized = quantize(q)
    if writer is not None:
        writer(k, v, slots, key, value, value_head_scales)
        return quantized
    assert tokens in (16, 32)
    write_resident_kv[(8192 // tokens, 1, 1)](
        k, v, slots, value_head_scales, key.packed_codes, key.packed_scales, key.words,
        value.codes, value.scales, *k.stride()[:2], *v.stride()[:2],
        value.codes.stride(0), value.scales.stride(0), pages * page_size, tokens,
        num_warps=4, multibuffer=False, enable_fp_fusion=False,
    )
    return quantized


@triton.jit
def prepare_resident_value(
    value, table, fp16, bf16, descriptors, head_scales,
    VP: tl.constexpr, VR: tl.constexpr, VH: tl.constexpr, PHYSICAL: tl.constexpr, PAGE_BITS: tl.constexpr, EMIT_ALL_VALID: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile == 0:
        pair = tl.arange(0, 128)
        p0 = tl.load(table + 2 * pair)
        p1 = tl.load(table + 2 * pair + 1)
        valid0 = (p0 >= 0) & (p0 < PHYSICAL)
        valid1 = (p1 >= 0) & (p1 < PHYSICAL)
        p0 = tl.where(valid0, p0, 0)
        p1 = tl.where(valid1, p1, 0)
        tl.store(descriptors + pair, p0 | (p1 << PAGE_BITS)
                 | (valid0.to(tl.int32) << (2 * PAGE_BITS)) | (valid1.to(tl.int32) << (2 * PAGE_BITS + 1)))
        if EMIT_ALL_VALID:
            tl.store(descriptors + 131, tl.min((valid0 & valid1).to(tl.int32), axis=0))
        first = tl.min(tl.where(valid0, 2 * pair, tl.where(valid1, 2 * pair + 1, 256)), axis=0)
        tl.store(descriptors + 130, first)
        head = tl.arange(0, 2)
        tl.store(descriptors + 128 + head, tl.load(head_scales + head).to(tl.int32, bitcast=True))
    physical = tl.load(table + tile % 256)
    physical = tl.where((physical >= 0) & (physical < PHYSICAL), physical, 0)
    rows, cols = tl.arange(0, 128), tl.arange(0, 128)
    offsets = physical * VP + rows[:, None] * VR + tile // 256 * VH + cols[None, :]
    codes = tl.load(value + offsets)
    dst = (tile * 128 + rows[:, None]) * 128 + cols[None, :]
    tl.store(fp16 + dst, codes.to(tl.float16))
    tl.store(bf16 + dst, codes.to(tl.bfloat16))


def buffers(key, table):
    assert isinstance(key, ResidentKey) and key.packed_codes.shape[1:] == (2, 128, 128)
    assert table.shape == (1, 256) and table.is_contiguous()
    shape = (1, 2, 128, 256, 128)
    device = key.packed_codes.device
    return (key.packed_codes, key.packed_scales, key.words,
            torch.empty(shape, dtype=torch.float16, device=device),
            torch.empty(shape, dtype=torch.bfloat16, device=device))


def prepare(key, value, table, prepared, tile, descriptors, head_scales, *, emit_all_valid=False):
    assert isinstance(key, ResidentKey) and tile == 128
    assert value.codes.shape == key.codes.shape and value.codes.stride(-1) == 1
    physical = key.packed_codes.shape[0]
    page_bits = 8 if physical <= 256 else 14
    assert physical <= (1 << page_bits)
    assert descriptors.shape == (136,) and head_scales.dtype == torch.float32
    prepare_resident_value[(512,)](value.codes, table, *prepared[3:], descriptors, head_scales,
                                  *value.codes.stride()[:3], physical, page_bits, emit_all_valid, num_warps=4, multibuffer=False)
