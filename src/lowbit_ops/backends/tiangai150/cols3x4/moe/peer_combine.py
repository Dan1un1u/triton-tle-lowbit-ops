"""Two local TP ranks on a single board. Exact BF16 push plus an ordered barrier.

A diagnostic uses one dedicated allocation per rank, not a pointer into a shared
allocator. Only the two processes in their own ephemeral job exchange IPC handles.
No handles are serialized to disk or written to reports.
"""

import ctypes as C
import torch
import torch.distributed as dist
import triton
import triton.language as tl


# CUDA-compatible CoreX Runtime ABI (cudaIpcMemHandle_t).
class Handle(C.Structure):
    _fields_ = [("opaque", C.c_ubyte * 64)]


class Buffer:
    def __init__(self, ptr, device):
        self.value = ptr
        self.dtype = torch.bfloat16
        self.device = device

    def data_ptr(self):
        return self.value


def require(status):
    if status:
        raise RuntimeError("CoreX IPC status " + str(status))


class Pair:
    def __init__(self, group=None, words=8192 * 2048):
        self.group = group
        self.rank = dist.get_rank(group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        if dist.get_world_size(group) != 2:
            raise ValueError("expected a local group of exactly two ranks")
        self.lib = C.CDLL("libcudart.so")
        self.owner = C.c_void_p()
        self.remote = C.c_void_p()
        # Size follows the selected packet format. Each consumer checks
        # the required capacity before launching its writer.
        if not isinstance(words, int) or words <= 0 or words % 2:
            raise ValueError("Expected a positive number of aligned 16-bit words")
        self.words = words
        self.flag = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.cursor = 0
        require(
            self.lib.cudaMalloc(C.byref(self.owner), C.c_size_t(2 * 2 * self.words))
        )
        local = Handle()
        require(self.lib.cudaIpcGetMemHandle(C.byref(local), self.owner))
        data = torch.tensor(list(local.opaque), device=self.device, dtype=torch.uint8)
        gather = [torch.empty_like(data), torch.empty_like(data)]
        dist.all_gather(gather, data, group=group)
        other = Handle.from_buffer_copy(bytes(gather[1 - self.rank].tolist()))
        require(self.lib.cudaIpcOpenMemHandle(C.byref(self.remote), other, C.c_uint(1)))
        dist.barrier(group=group)
        self.buffers = [
            (
                Buffer(self.owner.value + 2 * j * self.words, self.device),
                Buffer(self.remote.value + 2 * j * self.words, self.device),
            )
            for j in (0, 1)
        ]

    def fence(self):
        # A one-element collective follows the producer kernel on this stream.
        # Alternating buffers protect the reader of the previous iteration.
        dist.all_reduce(self.flag, group=self.group)

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        require(self.lib.cudaIpcCloseMemHandle(self.remote))
        dist.barrier(group=self.group)
        require(self.lib.cudaFree(self.owner))


@triton.jit
def _push(X, W, local, remote, BN: tl.constexpr, REDUCE: tl.constexpr):
    p = tl.program_id(0)
    t = p // (2048 // BN)
    cols = (p % (2048 // BN)) * BN + tl.arange(0, BN)
    out = t * 2048 + cols
    if REDUCE:
        acc = tl.full((BN,), 0.0, tl.float32)
        for j in tl.static_range(8):
            h = tl.load(X + (t * 8 + j) * 2048 + cols).to(tl.float32)
            w = tl.load(W + t * 8 + j).to(tl.float32)
            acc += w * h
        value = acc.to(tl.bfloat16)
    else:
        value = tl.load(X + out)
    tl.store(local + out, value)
    tl.store(remote + out, value)


@triton.jit
def _add(Local, Peer, Out, BN: tl.constexpr):
    i = tl.program_id(0) * BN + tl.arange(0, BN)
    a = tl.load(Local + i).to(tl.float32)
    b = tl.load(Peer + i).to(tl.float32)
    tl.store(Out + i, a + b)


def exchange(pair, x, w, bn=1024, warps=4, reduction=True):
    assert x.is_contiguous() and x.dtype == torch.bfloat16
    assert x.numel() == pair.words * (8 if reduction else 1)
    assert w.dtype == torch.float32 and w.is_contiguous() and w.numel() == 65536
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    local = torch.empty((8192, 2048), device=x.device, dtype=x.dtype)
    _push[(pair.words // bn,)](
        x, w, local, peer, bn, reduction, num_warps=warps, enable_fp_fusion=False
    )
    pair.fence()
    _add[(pair.words // 2048,)](local, own, local, 2048, num_warps=4)
    return local


@triton.jit
def _put(X, W, Dst, BN: tl.constexpr, REDUCE: tl.constexpr):
    p = tl.program_id(0)
    t = p // (2048 // BN)
    cols = (p % (2048 // BN)) * BN + tl.arange(0, BN)
    out = t * 2048 + cols
    if REDUCE:
        acc = tl.full((BN,), 0.0, tl.float32)
        for j in tl.static_range(8):
            h = tl.load(X + (t * 8 + j) * 2048 + cols).to(tl.float32)
            w = tl.load(W + t * 8 + j).to(tl.float32)
            acc += w * h
        value = acc.to(tl.bfloat16)
    else:
        value = tl.load(X + out)
    tl.store(Dst + out, value)


def pull(pair, x, w, bn=1024, warps=4, reduction=True):
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    local = torch.empty((8192, 2048), device=x.device, dtype=x.dtype)
    _put[(pair.words // 1024,)](
        x, w, own, 1024, reduction, num_warps=4, enable_fp_fusion=False
    )
    pair.fence()
    _add[(pair.words // bn,)](own, peer, local, bn, num_warps=warps)
    return local


@triton.jit
def _duplex(X, W, Own, Peer, Out, BN: tl.constexpr, REDUCE: tl.constexpr):
    p = tl.program_id(0)
    t = p // (2048 // BN)
    cols = (p % (2048 // BN)) * BN + tl.arange(0, BN)
    i = t * 2048 + cols
    peer = tl.load(Peer + i).to(tl.float32)
    local = tl.load(Own + i).to(tl.float32)
    out = i + 4096 * 2048
    if REDUCE:
        acc = tl.full((BN,), 0.0, tl.float32)
        for j in tl.static_range(8):
            h = tl.load(X + ((t + 4096) * 8 + j) * 2048 + cols).to(tl.float32)
            w = tl.load(W + (t + 4096) * 8 + j).to(tl.float32)
            acc += w * h
        value = acc.to(tl.bfloat16)
    else:
        value = tl.load(X + out)
    tl.store(Out + i, peer + local)
    tl.store(Peer + out, value)
    tl.store(Out + out, value)


@triton.jit
def _tail(Local, Peer, BN: tl.constexpr):
    i = tl.program_id(0) * BN + tl.arange(0, BN) + 4096 * 2048
    a = tl.load(Local + i).to(tl.float32)
    b = tl.load(Peer + i).to(tl.float32)
    tl.store(Local + i, a + b)


def duplex(pair, x, w, bn=1024, warps=4, reduction=True):
    own, peer = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    local = torch.empty((8192, 2048), device=x.device, dtype=x.dtype)
    _put[(pair.words // 2048,)](
        x, w, own, 1024, reduction, num_warps=4, enable_fp_fusion=False
    )
    pair.fence()
    _duplex[(pair.words // (2 * bn),)](
        x, w, own, peer, local, bn, reduction, num_warps=warps, enable_fp_fusion=False
    )
    pair.fence()
    _tail[(pair.words // 4096,)](local, own, 2048, num_warps=4)
    return local
