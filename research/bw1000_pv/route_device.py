"""Top-8 routing for one Decode row. Keep router projection and renormalization."""
import triton
import triton.language as tl
import torch


@triton.jit
def _rank8(Gate, Weight, Id, Source, METHOD: tl.constexpr):
    i = tl.arange(0, 128)
    value = tl.load(Gate + i).to(tl.float32)
    if METHOD == 2:
        # Control preserving the original order: softmax, select, renormalize.
        num = tl.exp(value - tl.max(value, 0))
        p = num / tl.sum(num, 0)
    else:
        p = value
    # BF16 scores have 16 unused low bits when widened to FP32. Encode a
    # secondary key favouring smaller expert IDs for exactly equal scores.
    if METHOD == 0:
        raw = tl.where(p == 0.0, 0.0, p).to(tl.int32, bitcast=True)
        key = (raw ^ ((raw >> 31) & 0x7fff0000)) | (127 - i)
        chosen = tl.full((128,), 0, tl.int32)
        for j in tl.static_range(8):
            win = tl.max(key, 0)
            chosen = tl.where(i == j, win, chosen)
            key = tl.where(key == win, -2147483647, key)
        ids = 127 - (chosen & 127)
        row = ((chosen ^ ((chosen >> 31) & 0x7fff0000)) & -65536).to(tl.float32, bitcast=True)
    else:
        ids = tl.full((128,), 0, tl.int32)
        row = tl.full((128,), 0., tl.float32)
        for j in tl.static_range(8):
            win, idx = tl.max(p, 0, return_indices=True)
            ids = tl.where(i == j, idx, ids)
            row = tl.where(i == j, win, row)
            p = tl.where(i == idx, -float("inf"), p)
    if METHOD != 2:
        best = tl.max(tl.where(i < 8, row, -float("inf")), 0)
        row = tl.exp(row - best)
    w = tl.where(i < 8, row, 0.)
    tl.store(Id + i, ids, i < 8)
    tl.store(Source + i, i, i < 8)
    tl.store(Weight + i, w / tl.sum(w, 0), i < 8)


MODES = {"key": 0, "index": 1, "soft": 2}


def route(weight, idx, source, gate, renorm, method):
    assert renorm and gate.shape == (1, 128) and gate.dtype == torch.bfloat16 and gate.is_contiguous()
    assert all(x.is_contiguous() and x.shape == (1, 8) for x in (weight, idx, source))
    assert weight.dtype == torch.float32 and idx.dtype == source.dtype == torch.int32
    return _rank8[(1,)](gate, weight, idx, source, MODES[method], num_warps=1, enable_fp_fusion=False)
