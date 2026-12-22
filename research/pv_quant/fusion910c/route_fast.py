"""Candidate launch helpers for the ordered INT32 reduction only."""

from hashlib import sha256
from pathlib import Path
import ctypes
import torch
import torch_npu
from triton.backends.ascend.driver import NPUUtils
import triton
import triton.language as tl
from route_tiles import N, shifts, MAX_SHIFT

BIN = "2ad32a846d5ea8de34740c645bcfa83cf5c5c621709c4c2e942349ef3e389cda"
LAUNCH = {}


def cce(symbol, *tensors):
    if symbol not in LAUNCH:
        code = Path(__file__).with_name("route_fast.o").read_bytes()
        assert sha256(code).hexdigest() == BIN
        h = NPUUtils().load_binary(symbol, code, 0, torch.npu.current_device(), "aiv")
        assert h[0] and h[1]
        ptr = ctypes.c_void_p
        driver = ctypes.CDLL("libruntime.so")
        driver.rtKernelLaunch.argtypes = [
            ptr,
            ctypes.c_uint32,
            ptr,
            ctypes.c_uint32,
            ptr,
            ptr,
        ]
        driver.rtKernelLaunch.restype = ctypes.c_int
        LAUNCH[symbol] = h, driver
    handle, runtime = LAUNCH[symbol]
    assert len(tensors) == 3 and all(
        x.is_contiguous() and x.device.type == "npu" for x in tensors
    )
    args = (ctypes.c_void_p * 3)(*(a.data_ptr() for a in tensors))
    status = runtime.rtKernelLaunch(
        handle[1],
        48,
        ctypes.byref(args),
        ctypes.sizeof(args),
        None,
        torch.npu.current_stream().npu_stream,
    )
    assert status == 0, status


@triton.jit
def apply_gain(rows, ids, gains, dst, TILE: tl.constexpr, WIDTH: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    keys = tl.load(ids + i)
    x = tl.load(rows + i)
    source = tl.arange(0, WIDTH)
    selected = tl.full((TILE,), 0, tl.float32)
    for block in tl.static_range(32768 // WIDTH):
        bank = tl.load(gains + source + block * WIDTH)
        p = keys - block * WIDTH
        sample = tl.gather(bank, tl.maximum(0, tl.minimum(p, WIDTH - 1)), axis=0)
        selected = tl.where((p >= 0) & (p < WIDTH), sample, selected)
    tl.store(dst + i, x * selected)


def align(kind, rows, order, ids):
    out = torch.empty_like(rows)
    if kind == "max":
        out.zero_()
        cce("route_scatter_peak", rows, ids, out)
    elif kind == "nd32":
        torch_npu.npu_scatter_nd_update_(out, order.view(-1, 1), rows)
    elif kind == "index":
        out.index_copy_(0, order.long(), rows)
    else:
        assert kind == "scatter"
        out.scatter_(0, order.long(), rows)
    return out


def bounds(rows, q):
    gain = torch.empty((N,), dtype=torch.float32, device=rows.device)
    inv = torch.empty_like(gain)
    shifts[(N // 128,)](
        rows, gain, inv, q, 128, MAX_SHIFT, num_warps=4, multibuffer=False
    )
    return gain, inv


def adjust(kind, rows, ids, gain):
    if kind == "index":
        return rows * gain.index_select(0, ids)
    if kind == "torch":
        return rows * gain.gather(0, ids.long())
    assert kind in ("bank8", "bank16")
    new = torch.empty_like(rows)
    apply_gain[(N * 8 // 1024,)](
        rows,
        ids,
        gain,
        new,
        1024,
        8192 if kind == "bank8" else 16384,
        num_warps=4,
        multibuffer=False,
    )
    return new


def restore(width, acc, inv):
    assert width in (2, 4) and acc.dtype == torch.int32 and acc.shape == (N, 2048)
    assert inv.numel() == N and inv.dtype == torch.float32
    out = torch.empty_like(acc, dtype=torch.bfloat16)
    cce("route_restore_" + str(width), acc, inv, out)
    return out
