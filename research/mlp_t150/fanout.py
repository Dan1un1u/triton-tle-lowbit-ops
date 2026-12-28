"""Preserve route order. Read each source once, scatter to eight destination rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fanout(
    X,
    S,
    Dst,
    XO,
    SO,
    M: tl.constexpr,
    B: tl.constexpr,
    CACHE: tl.constexpr,
    ROUTES: tl.constexpr,
):
    pid = tl.program_id(0)
    rs = (pid // (512 // B) % (8192 // M)) * M + tl.arange(0, M)
    b = pid % (512 // B)
    k = b * B + tl.arange(0, B)
    rp = pid // ((512 // B) * (8192 // M)) * ROUTES
    x = tl.load(X + rs[:, None] * 512 + k[None, :])
    scale = tl.load(S + rs)
    for i in tl.static_range(ROUTES):
        dst = tl.load(Dst + rs * 8 + rp + i).to(tl.int32)
        tl.store(XO + dst[:, None] * 512 + k[None, :], x, cache_modifier=CACHE)
        if B == 512:
            tl.store(SO + dst, scale)
        else:
            tl.store(SO + dst, scale, b == 0)


def expand(codes, scales, dst, m=2, k=512, warps=4, cache="", routes=8, res=None):
    rows = codes.shape[0]
    assert rows in (4096, 8192) and dst.numel() == rows * 8 and rows % m == 0
    out = torch.empty((rows * 8, 2048), device=codes.device, dtype=torch.int8)
    s = torch.empty(
        (rows * 8, *scales.shape[1:]), device=scales.device, dtype=scales.dtype
    )
    assert dst.is_contiguous() and codes.is_contiguous() and scales.is_contiguous()
    h = _fanout[(rows // m * (512 // k) * (8 // routes),)](
        codes.view(torch.int32),
        scales,
        dst,
        out.view(torch.int32),
        s,
        m,
        k,
        cache,
        routes,
        num_warps=warps,
    )
    if res is not None:
        res.update(regs=h.n_regs, spills=h.n_spills, smem=h.metadata.shared)
    return out, s
