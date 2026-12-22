"""Route A's prefix statistic for B's two protected FP pages.

C8 and Decode keep the original codes. Only interior PV sees clipped residuals.
The first and causal FP16 pages use the *exact* residual, including +/-254.
"""
import torch
import triton
import triton.language as tl

from center_runtime import Center as Original


@triton.jit
def _parts(raw, sums):
    group = tl.program_id(0) % 8
    tile = tl.program_id(0) // 8
    lane = tl.arange(0, 32)
    base = ((tile // 2 * 8 + group) * 512 + (tile % 2) * 256) * 32
    idx = base + tl.arange(0, 256)[:, None] * 32 + lane[None, :]
    v = tl.load(raw + idx).to(tl.int32)
    tl.store(sums + tile*256 + group*32 + lane, tl.sum(v, axis=0))


@triton.jit
def _finish(sums, scale, centers, packed, restore):
    group = tl.program_id(0)
    ch = group*32 + tl.arange(0, 32)
    # 15 / (16 * 8192) in integer, tie-to-even, including negative values.
    num = tl.sum(tl.load(sums + tl.arange(0, 32)[:, None]*256 + ch[None, :]), axis=0)*15
    value = (num + 65535 + ((num >> 17) & 1)) >> 17
    c = value.to(tl.float32)
    sv = tl.load(scale + ch)
    off = (group//4)*384 + (group%4)*32 + tl.arange(0, 32)
    pos = (group//4)*192 + (group%4)*32 + tl.arange(0, 32)
    tl.store(centers + ch, c.to(tl.float16))
    tl.store(packed + off, sv)
    tl.store(restore + pos + 64, c*sv.to(tl.float32))


@triton.jit
def _residual(raw, center, dst, bias, half, START: tl.constexpr, BIAS: tl.constexpr):
    page = tl.program_id(0) // 8 + START
    group = tl.program_id(0) % 8
    head = group // 4
    stripe = group % 4
    row = tl.arange(0, 8)
    col = tl.arange(0, 32)
    c = tl.load(center + group*32 + col)
    total = tl.full((32,), 0, tl.int32)
    for i in range(64):
        block = i // 16
        local = (i%16)*8 + row
        location = ((page*8 + group)*512 + block*128 + local[:, None])*32 + col[None, :]
        x = tl.load(raw + location).to(tl.float16) - c[None, :]
        clipped = tl.maximum(-128., tl.minimum(127., x))
        tl.store(dst + location, clipped.to(tl.int8))
        if BIAS:
            total += tl.sum(clipped.to(tl.int32), axis=0)
        y = x * 0.001953125
        sub = tl.arange(0, 2)
        lane = tl.arange(0, 16)
        index = ((((page*2 + head)*4 + block)*8 + stripe*2 + sub[None, :, None])*128
                 + local[:, None, None])*16 + lane[None, None, :]
        tl.store(half + index, tl.reshape(y, (8,2,16)))
    if BIAS:
        tl.store(bias + (page*8 + group)*32 + col, total*128)


class Center(Original):
    def __init__(self, raw, scale, values, bias=False):
        self.has_bias = bias
        self.sums = torch.empty((32,256), device=raw.device, dtype=torch.int32)
        super().__init__(raw, scale, values)

    def prepare(self):
        if self.center.dtype != torch.float16:
            self.center = self.center.view(torch.float16)
        assert self.scale.is_contiguous() and self.raw.is_contiguous()
        _parts[(32*8,)](self.raw, self.sums, num_warps=4, multibuffer=False)
        _finish[(8,)](self.sums, self.scale, self.center, self.packed,
                      self.packed.view(torch.float32), num_warps=4, multibuffer=False)

    def write(self, start, end=32768):
        assert 0<=start<end<=32768 and start%512 == end%512 == 0
        _residual[((end-start)//512*8,)](self.raw, self.center, self.storage,
                                         self.bias_out, self.half, start//512,
                                         self.has_bias, num_warps=4, multibuffer=False)
        for link in self.links:
            link.phase = self.values
