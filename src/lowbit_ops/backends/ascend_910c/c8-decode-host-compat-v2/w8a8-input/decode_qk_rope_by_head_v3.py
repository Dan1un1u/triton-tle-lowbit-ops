"""Single-token Qwen3 Q/K norm + NeoX RoPE with one vector task per head."""
import torch
import triton
import triton.language as tl


@triton.jit
def qk_rope_by_head(qkv, q, k, v, wq, wk, pos, cache):
    head = tl.program_id(0)
    index = tl.arange(0, 64)
    offset = head * 128 + index
    low_raw = tl.load(qkv + offset)
    high_raw = tl.load(qkv + offset + 64)
    lo, hi = low_raw.to(tl.float32), high_raw.to(tl.float32)
    factor = 1.0 / tl.sqrt(tl.sum(lo * lo + hi * hi, axis=0) * (1.0 / 128.0) + 1e-6)
    is_q = head < 16
    is_k = (head >= 16) & (head < 18)
    is_v = head >= 18

    q_low = tl.load(wq + index, is_q, 0).to(tl.float32)
    q_high = tl.load(wq + index + 64, is_q, 0).to(tl.float32)
    k_low = tl.load(wk + index, is_k, 0).to(tl.float32)
    k_high = tl.load(wk + index + 64, is_k, 0).to(tl.float32)
    a = (lo * factor * (q_low + k_low)).to(tl.bfloat16)
    b = (hi * factor * (q_high + k_high)).to(tl.bfloat16)

    position = tl.load(pos).to(tl.int32)
    c = tl.load(cache + position * 128 + index)
    s = tl.load(cache + position * 128 + index + 64)
    out_low = a * c - b * s
    out_high = b * c + a * s

    tl.store(q + offset, out_low, is_q)
    tl.store(q + offset + 64, out_high, is_q)
    k_offset = (head - 16) * 128 + index
    tl.store(k + k_offset, out_low, is_k)
    tl.store(k + k_offset + 64, out_high, is_k)
    v_offset = (head - 18) * 128 + index
    tl.store(v + v_offset, low_raw, is_v)
    tl.store(v + v_offset + 64, high_raw, is_v)


def launch(x, q, k, v, wq, wk, positions, cache):
    qk_rope_by_head[(20,)](x, q, k, v, wq, wk, positions, cache, num_warps=4,
                          multibuffer=False, enable_fp_fusion=False)
    return q, k, v


def by_head(x, wq, wk, positions, cache):
    assert x.shape == (1, 2560) and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert positions.shape == (1,) and positions.dtype == torch.int64
    assert cache.ndim == 2 and cache.shape[1] == 128 and cache.dtype == x.dtype and cache.is_contiguous()
    assert wq.shape == wk.shape == (128,) and wq.dtype == wk.dtype == x.dtype
    q, k, v = (torch.empty((1, width), device=x.device, dtype=x.dtype) for width in (2048, 256, 256))
    return launch(x, q, k, v, wq, wk, positions, cache)
