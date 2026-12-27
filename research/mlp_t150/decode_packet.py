"""One-hop two-rank reduction of a single decoded token.

Each word carries a BF16 and its 16-bit epoch. Two slots prevent a producer
from reusing an epoch until the corresponding consumer has left it. Explicit
bounded polling. Any timeout invalidates the entire run, including timings.
A diagnostic has its own dedicated, ephemeral IPC allocation.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _local_eight(X, W, cols, B: tl.constexpr):
    s = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(8):
        w = tl.load(W + j)
        x = tl.load(X + 2048 * j + cols).to(tl.float32)
        s = s + w * x
    return s.to(tl.bfloat16)


@triton.jit
def _local_row(X, W, Out, B: tl.constexpr):
    cols = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Out + cols, _local_eight(X, W, cols, B))


@triton.jit
def _read_packet(inbox, ATOMIC: tl.constexpr):
    if ATOMIC:
        return tl.atomic_add(inbox, 0, sem="acquire", scope="sys")
    return tl.load(inbox, volatile=True)


@triton.jit
def _publish(
    X,
    W,
    Out,
    Local,
    Peer,
    Times,
    Error,
    B: tl.constexpr,
    LIMIT: tl.constexpr,
    PULL: tl.constexpr,
    FENCE: tl.constexpr,
    ATOMIC: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * B + tl.arange(0, B)
    epoch = tl.load(Times + pid) + 1
    phase = epoch & 65535
    pos = (phase & 1) * 2048 + cols
    if PULL:
        outbox = Local.to(tl.pointer_type(tl.int32)) + pos
        inbox = Peer.to(tl.pointer_type(tl.int32)) + pos
    else:
        outbox = Peer.to(tl.pointer_type(tl.int32)) + pos
        inbox = Local.to(tl.pointer_type(tl.int32)) + pos
    local = _local_eight(X, W, cols, B)
    bits = local.to(tl.uint16, bitcast=True).to(tl.int32)
    word = bits | (phase << 16)
    if ATOMIC:
        tl.atomic_xchg(outbox, word, sem="release", scope="sys")
    else:
        tl.store(outbox, word)
    if FENCE:
        tl.atomic_add(Times + pid, 0, sem="acq_rel", scope="sys")
    tl.debug_barrier()
    recv = _read_packet(inbox, ATOMIC)
    stale = tl.max((((recv >> 16) & 65535) != phase).to(tl.int32), 0)
    it = 0
    while (stale != 0) & (it < LIMIT):
        recv = _read_packet(inbox, ATOMIC)
        stale = tl.max((((recv >> 16) & 65535) != phase).to(tl.int32), 0)
        it += 1
    if stale != 0:
        tl.store(Error + pid, epoch)
    tl.store(Times + pid, epoch)
    other = recv.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(Out + cols, local.to(tl.float32) + other.to(tl.float32))


def local(x, w, b=64, warps=1):
    out = torch.empty((1, 2048), device=x.device, dtype=x.dtype)
    _local_row[(2048 // b,)](x, w, out, b, num_warps=warps, enable_fp_fusion=False)
    return out


class Endpoint:
    def __init__(self, pair, b=128, warps=1, limit=4096, mode="push"):
        import ctypes as C
        from peer_combine import require

        assert pair.words >= 4096 and b >= 32 and 2048 % b == 0
        self.pair = pair
        self.b = b
        self.warps = warps
        self.limit = limit
        self.mode = mode
        self.times = torch.zeros(2048 // b, dtype=torch.int32, device=pair.device)
        self.error = torch.zeros_like(self.times)
        require(pair.lib.cudaMemset(pair.owner, 0, C.c_size_t(4096 * 4)))
        torch.cuda.synchronize()
        torch.distributed.barrier(group=pair.group)

    def run(self, x, w):
        assert x.shape == (8, 2048) and x.is_contiguous() and x.dtype == torch.bfloat16
        assert w.numel() == 8 and w.dtype == torch.float32 and w.is_contiguous()
        out = torch.empty((1, 2048), device=x.device, dtype=x.dtype)
        _publish[(2048 // self.b,)](
            x,
            w,
            out,
            *self.pair.buffers[0],
            self.times,
            self.error,
            self.b,
            self.limit,
            self.mode.startswith("pull"),
            self.mode.endswith("fence"),
            self.mode.endswith("atomic"),
            num_warps=self.warps,
            enable_fp_fusion=False,
        )
        return out

    def report(self):
        t = self.times.cpu()
        e = self.error.cpu()
        return dict(
            least=int(t.min()),
            most=int(t.max()),
            timeouts=int((e != 0).sum()),
            last_error=int(e.max()),
        )
