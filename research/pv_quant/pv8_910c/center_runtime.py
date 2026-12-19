"""Construct a private centered V page for integer PV. C8/Decode keep original V."""

import torch
import triton
import triton.language as tl


@triton.jit
def _parts(raw, sums):
    g = tl.program_id(0) % 8
    tile = tl.program_id(0) // 8
    lane = tl.arange(0, 32)
    base = ((tile // 2 * 8 + g) * 512 + (tile % 2) * 256) * 32
    idx = base + tl.arange(0, 256)[:, None] * 32 + lane[None, :]
    v = tl.load(raw + idx).to(tl.int32)
    tl.store(sums + tile * 256 + g * 32 + lane, tl.sum(v, axis=0))


@triton.jit
def _finish(sums, raw, scale, centers, packed, N: tl.constexpr, SHIFT: tl.constexpr):
    g = tl.program_id(0)
    lane = tl.arange(0, 32)
    channel = g * 32 + lane
    out = (g // 4) * 512 + (g % 4) * 32 + lane
    part = tl.load(sums + tl.arange(0, N)[:, None] * 256 + channel[None, :])
    weighted = tl.sum(part, axis=0) * 15
    # round_even(15/16 * mean(prefix)); only integer additions and shifts.
    value = (weighted + ((1 << (SHIFT - 1)) - 1) + ((weighted >> SHIFT) & 1)) >> SHIFT
    c = value.to(tl.float32).to(tl.bfloat16)
    tl.store(centers + channel, c)
    tl.store(packed + out, tl.load(scale + channel))
    tl.store(packed + out + 128, c)
    t = tl.arange(0, 2)[:, None]
    first = tl.load(raw + g * 512 * 32 + t * 32 + lane[None, :]).to(
        tl.float32
    ) * tl.load(scale + channel)[None, :].to(tl.float32)
    tl.store(
        packed + out[None, :] + 256 + 128 * t,
        first.to(tl.bfloat16, fp_downcast_rounding="rtne"),
    )


@triton.jit
def _center(raw, center, dst, b0, b1, words, B: tl.constexpr, FIRST: tl.constexpr):
    page = tl.program_id(0) // 8 + FIRST
    g = tl.program_id(0) % 8
    lane = tl.arange(0, 32)
    ch = g * 32 + lane
    col = (page * 8 + g) * 32 + lane
    c = tl.load(center + ch).to(tl.float32).to(tl.int32)
    peak = tl.full((32,), 0, tl.int32)
    for i in tl.static_range(512 // B):
        row = i * B + tl.arange(0, B)
        idx = ((page * 8 + g) * 512 + row[:, None]) * 32 + lane[None, :]
        v = tl.load(raw + idx).to(tl.int32)
        diff = v - c[None, :]
        eligible = tl.where((page * 512 + row[:, None]) == 0, 0, diff)
        peak = tl.maximum(peak, tl.max(tl.abs(eligible), axis=0))
    two = peak > 127
    # The Fixpipe VDEQF16 LUT contains a 32-bit float scale in each low word.
    tl.store(words + 2 * col, tl.where(two, 0x3B800000, 0x3B000000))
    tl.store(words + 2 * col + 1, tl.full((32,), 0, tl.int32))
    sm = tl.full((32,), 0, tl.int32)
    sz = tl.full((32,), 0, tl.int32)
    for i in tl.static_range(512 // B):
        row = i * B + tl.arange(0, B)
        idx = ((page * 8 + g) * 512 + row[:, None]) * 32 + lane[None, :]
        v = tl.load(raw + idx).to(tl.int32)
        z = v - c[None, :]
        pair = z >> 1
        rounded = pair + ((pair & z) & 1)
        main = tl.maximum(-128, tl.minimum(127, tl.where(two[None, :], rounded, z)))
        tl.store(dst + idx, main.to(tl.int8))
        sm += tl.sum(main, 0)
        sz += tl.sum(v, 0)
    tl.store(b0 + col, sm * 128)
    tl.store(b1 + col, sz * 128)


def attention_mask(device):
    """Include precisely the visible keys, including the diagonal."""
    rows = torch.arange(512, dtype=torch.int32)
    mask = torch.where(rows[:, None] >= rows[None, :], 65504.0, -10000.0).half()
    return mask.reshape(-1).view(torch.int8).to(device)


class Center:
    """Temporary V workspace. No writes to the original C8 cache."""

    def __init__(self, raw, scale, context=32768):
        self.raw = raw
        self.scale = scale
        assert raw.ndim == 5 and raw.shape[0] >= 64 and raw.shape[1:] == (2, 4, 512, 32)
        assert raw.dtype == torch.int8 and raw.is_contiguous()
        self.storage = torch.empty(
            (66, 2, 4, 512, 32), dtype=torch.int8, device=raw.device
        )
        self.bias_out = self.storage[64].view(torch.int32).view(-1)[: 64 * 256]
        self.full_bias = self.storage[64].view(torch.int32).view(-1)[64 * 256 :]
        self.words = self.storage[65].view(torch.int32).view(-1)
        self.sums = torch.empty((64, 256), dtype=torch.int32, device=raw.device)
        self.center = torch.empty((2, 128), dtype=torch.bfloat16, device=raw.device)
        self.packed = torch.empty((2, 512), dtype=torch.bfloat16, device=raw.device)
        self.links = []
        self.prepare(context)
        self.write(0)

    def bind(self, link, wide=False):
        offset = (24 if wide else 12) * 1024**2
        assert link.workspace.nbytes < offset
        mask = attention_mask(self.raw.device)
        link.scale = self.packed.view(torch.float32)
        link.phase = self.raw.view(torch.bfloat16)
        link.workspace = torch.empty(
            offset + mask.numel(), device=self.raw.device, dtype=torch.int8
        )
        link.workspace[offset:].copy_(mask)
        self.links.append(link)

    def prepare(self, context=32768):
        assert context in (16384, 24576, 32768)
        assert (
            self.scale.shape == (2, 128)
            and self.scale.dtype == torch.bfloat16
            and self.scale.is_contiguous()
        )
        n = 32 if context == 16384 else 64
        _parts[(n * 8,)](self.raw, self.sums, num_warps=4, multibuffer=False)
        _finish[(8,)](
            self.sums,
            self.raw,
            self.scale,
            self.center,
            self.packed,
            n,
            17 if n == 32 else 18,
            num_warps=4,
            multibuffer=False,
        )

    def write(self, start, end=32768):
        assert (
            start in (0, 8192, 16384, 24576) and start < end <= 32768 and end % 512 == 0
        )
        _center[(((end - start) // 512) * 8,)](
            self.raw,
            self.center,
            self.storage,
            self.bias_out,
            self.full_bias,
            self.words,
            128,
            start // 512,
            num_warps=4,
            multibuffer=False,
        )
        for link in self.links:
            link.phase = self.raw.view(torch.bfloat16)
