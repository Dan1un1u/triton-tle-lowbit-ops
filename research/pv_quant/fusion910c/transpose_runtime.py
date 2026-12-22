"""Prepack each physical V page once for all 128-channel integer PV reads.

Keep the C8 cache and P codes unchanged. Protected pages still consume FP16,
and each rank retains its own original cache for graph Decode.
"""
import triton
import triton.language as tl

from center_runtime import Center as Base


@triton.jit
def _prepare_v(raw, dst, bias, half, START_PAGE: tl.constexpr, SWAP: tl.constexpr):
    pid = tl.program_id(0)
    page = pid // 8 + START_PAGE
    group = pid % 8
    head = group // 4
    stripe = group % 4
    row = tl.arange(0, 128)
    col = tl.arange(0, 32)
    total = tl.full((32,), 0, tl.int32)
    for pair in tl.static_range(4):
        loc = ((page * 8 + group) * 512 + pair*128 + row[:, None])*32 + col[None, :]
        x = tl.load(raw + loc)
        base = ((page * 2 + head) * 4 + pair)*128*128
        if SWAP:
            # [k//32, d, k%32] is the native 16x32 block order for L0B.
            z = tl.trans(tl.reshape(x, (4, 32, 32)), 0, 2, 1)
            kk = tl.arange(0, 4)
            tiled = ((kk[:, None, None] * 128 + stripe * 32 + col[None, :, None])
                     * 32 + col[None, None, :])
            tl.store(dst + base + tiled, z)
        else:
            tl.store(dst + base + (stripe * 128 + row[:, None])*32 + col[None, :], x)
        total += tl.sum(x.to(tl.int32), axis=0)
        y = x.to(tl.float16)*0.001953125
        sub = tl.arange(0, 2)
        lane = tl.arange(0, 16)
        index = ((((page * 2 + head) * 4 + pair) * 8 + stripe * 2 + sub[None, :, None])*128
                 + row[:, None, None])*16 + lane[None, None, :]
        tl.store(half+index, tl.reshape(y, (128, 2, 16)))
    tl.store(bias + (page*8 + group)*32 + col, total*128)


class Center(Base):
    def __init__(self, raw, scale, values, swap):
        self.swap = swap
        super().__init__(raw, scale, values)

    def write(self, start, end=32768):
        assert 0 <= start < end <= 32768 and start%512 == end%512 == 0
        _prepare_v[((end-start)//512*8,)](
            self.raw, self.storage, self.bias_out, self.half, start//512, self.swap,
            num_warps=4, multibuffer=False)
        for link in self.links:
            link.phase = self.values

    def unpack(self):
        cells = self.storage[:64].cpu()
        if self.swap:
            return cells.view(64,2,4,4,128,32).permute(0,2,3,5,1,4).reshape(32768,2,128)
        return cells.view(64,2,4,4,128,32).permute(0,2,4,1,3,5).reshape(32768,2,128)
