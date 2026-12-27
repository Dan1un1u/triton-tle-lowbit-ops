"""Decode-only fragments. The K/V physical layout, scales and page table stay fixed."""
import ctypes
import hashlib
import math
from pathlib import Path

import torch
import triton
import triton.language as tl

from backends.hygon_bw1000.decode_paged import _merge_columns
from backends.hygon_bw1000.matrix_value_decode import load_matrix_value_decode

CONTROL = "libbw1000-attention-decode-fragment-mask.so"


def load(path):
    base = load_matrix_value_decode(Path(CONTROL).resolve())
    lib = ctypes.CDLL(str(Path(path).resolve()))
    fun = lib.run_pair
    fun.argtypes, fun.restype = base.argtypes, base.restype
    return base, fun, hashlib.sha256(Path(path).read_bytes()).hexdigest()


@triton.jit
def _packet_merge(Partial, Maximum, Mass, Out, SPLITS: tl.constexpr, PAD: tl.constexpr,
                  PACKETS: tl.constexpr):
    # Each packet is four adjacent channels by eight query heads. A wave
    # generated this fragment in [8,4] order. The column map is inverted once,
    # on the final output instead of every page pair.
    kv = tl.program_id(0)
    first = tl.program_id(1) * PACKETS
    h = tl.arange(0, 8)
    s = tl.arange(0, PAD)
    base = kv * SPLITS + s
    index = base[:, None] * 8 + h[None, :]
    peaks = tl.load(Maximum + index, s[:, None] < SPLITS, other=-float("inf"))
    total = tl.load(Mass + index, s[:, None] < SPLITS, other=0.)
    top = tl.max(peaks, 0)
    top = tl.where(top == -float("inf"), 0., top)
    w = tl.exp2(peaks - top[None, :])
    denom = tl.maximum(tl.sum(w * total, 0), 1.)
    c = tl.arange(0, PACKETS * 32)
    off = first * 32 + c
    idx = base[:, None] * 1024 + off[None, :]
    partial = tl.load(Partial + idx, s[:, None] < SPLITS, other=0.)
    terms = tl.reshape(partial, (PAD, PACKETS, 8, 4)) * w[:, None, :, None]
    y = tl.sum(terms, 0) / denom[None, :, None]
    row = kv * 8 + (off // 4) % 8
    col = (off // 128) * 16 + ((off // 32) % 4) + (off % 4) * 4
    tl.store(Out + row * 128 + col, tl.reshape(y, (PACKETS * 32,)))


@triton.jit
def _tail_merge(Partial, Maximum, Mass, Out, SPLITS: tl.constexpr, COLS: tl.constexpr):
    # 32768 + (1..128) keys. The 257th partial must not double the whole
    # reduction size. Fuse it at the last step. FP32 sum order may differ.
    tl.static_assert(SPLITS == 257)
    h = tl.program_id(0)
    c = tl.program_id(1)*COLS + tl.arange(0, COLS)
    s = h*SPLITS + tl.arange(0, 256)
    last = h*SPLITS + 256
    x = tl.load(Maximum + s)
    extra = tl.load(Maximum + last)
    top = tl.maximum(tl.max(x, axis=0), extra)
    safe = tl.where(top == -float("inf"), 0., top)
    a = tl.exp2(x-safe)
    b = tl.exp2(extra-safe)
    den = tl.sum(a*tl.load(Mass+s), 0) + b*tl.load(Mass+last)
    num = tl.sum(tl.load(Partial+s[:, None]*128+c[None, :])*a[:, None], 0)
    num += tl.load(Partial+last*128+c)*b
    tl.store(Out+h*128+c, num/tl.maximum(den, 1.))


def storage(keys, device):
    n = triton.cdiv(keys, 128)
    peak = torch.empty((32, n), device=device, dtype=torch.float32)
    part = torch.empty((32, n, 128), device=device, dtype=torch.float32)
    return part, peak, torch.empty_like(peak)


def issue(handle, mode, q, k, v, table, length, keys, buffers):
    args = (q.codes, k.codes, v.codes, q.scales, k.scales, v.scales, table, length, *buffers)
    assert q.codes.shape == (1, 32, 128) and k.codes.size(0) == v.codes.size(0)
    assert k.codes.shape[1:] == v.codes.shape[1:] == (64, 4, 128)
    assert q.codes.dtype == k.codes.dtype == v.codes.dtype == torch.int8
    assert q.scales.dtype == k.scales.dtype == v.scales.dtype == torch.float32
    assert table.dtype == length.dtype == torch.int32 and table.stride(-1) == 1
    assert table.size(-1) >= (keys+63)//64 and length.numel() == 1
    err = handle(*(x.data_ptr() for x in args), k.codes.size(0), keys, buffers[1].size(1),
                 *(x.stride(0) for x in (k.codes,v.codes,k.scales,v.scales)),
                 128**-.5 * math.log2(math.e), torch.cuda.current_stream(table.device).cuda_stream,
                 2, 5 if mode < 0 else mode)
    if err:
        raise RuntimeError(f"Decode mode {mode} HIP status {err}")
    return buffers


def merge(strategy, buffers, out):
    n = buffers[1].size(1)
    pad = triton.next_power_of_2(n)
    if strategy > 0:
        return _packet_merge[(4,32//strategy)](*buffers, out, n, pad, strategy, num_warps=4)
    if strategy == -1:
        return _tail_merge[(32,2)](*buffers, out, n, 64, num_warps=4)
    return _merge_columns[(32,2)](*buffers, out, n, pad, 64, num_warps=4)
