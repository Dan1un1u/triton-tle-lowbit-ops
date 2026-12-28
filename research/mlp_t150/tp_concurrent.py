"""Overlap Down and TP with configurable channel ranges and zero weight mirrors.

The expert partition remains [65536,384] on each die. Both ranks compute
the same 8192 tokens with different intermediate channels. Routing order,
round points and E2M7/32 group boundaries match the unpipelined TP arm.
The mixed launch consumes only columns finished by an earlier launch.
"""

import torch
import triton
import triton.language as tl
from down_store import _writeback
from seq_contiguous import _put
from tp_float import _unshift
from tp_precision import _unzip
from tp_modes import column_words


@triton.jit
def _column(X, W, S, SW, R, T, Ends, Tiles, Lookup, job, begin, WIDTH: tl.constexpr):
    tile = job // (WIDTH // 256)
    n = begin + job % (WIDTH // 256) * 256
    e = tl.load(Lookup + tile, tile < 383, 128)
    if e < 128:
        offset = tl.load(Tiles + e - 1, e > 0, 0)
        lo = tl.load(Ends + e - 1, e > 0, 0) + (tile - offset) * 256
        hi = tl.load(Ends + e)
        if hi - lo <= 128:
            _writeback(
                X, W, S, SW, R, T, e, lo, hi, n, 128, 256, 64, True, False, "", 1, False
            )
        else:
            _writeback(
                X, W, S, SW, R, T, e, lo, hi, n, 256, 256, 64, True, False, "", 1, False
            )


@triton.jit
def _tp_first(X, W, S, SW, R, T, Ends, Tiles, Lookup, WIDTH: tl.constexpr):
    _column(X, W, S, SW, R, T, Ends, Tiles, Lookup, tl.program_id(0), 0, WIDTH)


@triton.jit
def _tp_step(
    X,
    W,
    S,
    SW,
    R,
    T,
    Ends,
    Tiles,
    Lookup,
    V,
    P,
    Y,
    offset,
    WIDTH: tl.constexpr,
    NEXT: tl.constexpr,
    G: tl.constexpr,
    E: tl.constexpr = 2,
):
    pid = tl.program_id(0)
    TX: tl.constexpr = 2 * WIDTH // G
    DOT: tl.constexpr = 3 * (NEXT // 256)
    lane = pid % (TX + DOT)
    group = pid // (TX + DOT)
    if lane < TX:
        _put(T, V, P, Y, group * TX + lane, offset, WIDTH, G, 2, 8192, E)
    else:
        _column(
            X,
            W,
            S,
            SW,
            R,
            T,
            Ends,
            Tiles,
            Lookup,
            group * DOT + lane - TX,
            offset + WIDTH,
            NEXT,
        )


@triton.jit
def _tp_end(T, V, P, Y, WIDTH: tl.constexpr, G: tl.constexpr, E: tl.constexpr = 2):
    _put(T, V, P, Y, tl.program_id(0), 2048 - WIDTH, WIDTH, G, 2, 8192, E)


@triton.jit
def _remap(index, WIDTH: tl.constexpr):
    return (index // (WIDTH // 32)) * 64 + (index % (WIDTH // 32))


@triton.jit
def _tp_finish(B, Y, A: tl.constexpr, C: tl.constexpr, E: tl.constexpr = 2):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    # Each stripe is contiguous in peer memory and contiguous within a token
    # in the local output. The three stripes never overlap.
    first = _remap(row, A)
    last = _remap(row - (2048 - C) * 256, C) + (2048 - C) // 32
    if A + C < 2048:
        mid = _remap(row - A * 256, 2048 - A - C) + A // 32
        tail = tl.where(row < (2048 - C) * 256, mid, last)
    else:
        tail = last
    dst = tl.where(row < A * 256, first, tail)
    col = tl.arange(0, 32)
    loc = dst[:, None] * 32 + col[None, :]
    p = B.to(tl.pointer_type(tl.uint8))
    val = tl.load(Y + loc).to(tl.float32)
    src = row[:, None] * 32 + col[None, :]
    if E == 8:
        peer = tl.load(B + src).to(tl.float32)
    else:
        lo = tl.load(p + src).to(tl.int32)
        WID: tl.constexpr = -E if E < 0 else E
        if WID == 4:
            bits4 = tl.load(
                p + 16777216 + row[:, None] * 16 + tl.arange(0, 16)[None, :]
            ).to(tl.int32)
            exp = _unzip(bits4, 32, 32, 4)
        else:
            bits = tl.load(
                p + 16777216 + row[:, None] * 8 + tl.arange(0, 8)[None, :]
            ).to(tl.int32)
            hi = _unzip(bits, 32, 16, 4)
            exp = _unzip(hi, 32, 32, 2)
            if WID == 3:
                extra = tl.load(
                    p + 20971520 + row[:, None] * 4 + tl.arange(0, 4)[None, :]
                ).to(tl.int32)
                extra2 = _unzip(_unzip(extra, 32, 8, 4), 32, 16, 2)
                exp = exp | (_unzip(extra2, 32, 32, 1) << 2)
        header = p + 16777216 + WID * 2097152
        d = tl.load(header + row).to(tl.int32)
        if E < 0:
            mask = exp == ((1 << WID) - 1)
            rare = tl.load(header + 524288 + src, mask, 0).to(tl.int32)
            raw_exp = tl.where(mask, rare, d[:, None] - exp)
            peer = ((raw_exp << 23) | ((lo & 127) << 16) | ((lo & 128) << 24)).to(
                tl.float32, bitcast=True
            )
        else:
            peer = _unshift(lo, exp, d)
    tl.store(Y + loc, val + peer)


def launch_first(mat, width):
    """Shared by the full TP pipeline and the no-communication Down replay."""
    tiles = mat[-1].numel()
    return _tp_first[(tiles * (width // 256),)](
        *mat, width, num_warps=16, num_stages=2, enable_fp_fusion=False
    )


def run(pair, args, w, config, retain=False, info=None, bits=2):
    first, last, g, drain = config
    assert (
        first % 256 == last % 256 == 0
        and first >= 256
        and last >= 256
        and first + last <= 2048
    )
    assert g in (64, 128, 256, 512) and drain in (8, 16, 32, 64)
    assert pair.words >= column_words(bits) and args[-1].numel() == 383
    assert w.shape.numel() == 65536 and w.is_contiguous() and w.dtype == torch.float32
    x = args[0]
    assert x.shape == (65536, 384) and x.dtype == torch.int8 and x.is_contiguous()
    own, remote = pair.buffers[pair.cursor]
    pair.cursor ^= 1
    out = torch.empty((8192, 2048), device=x.device, dtype=torch.bfloat16)
    t = torch.empty((65536, 2048), device=x.device, dtype=out.dtype)
    mat = (*args[:5], t, *args[5:])
    opt = dict(num_warps=16, num_stages=2, enable_fp_fusion=False)
    ops = [launch_first(mat, first)]
    sizes = (
        (first, last) if first + last == 2048 else (first, 2048 - first - last, last)
    )
    start = 0
    for width, nxt in zip(sizes, sizes[1:]):
        grid = 128 * (2 * width // g + 3 * (nxt // 256))
        ops.append(
            _tp_step[(grid,)](*mat, w, remote, out, start, width, nxt, g, bits, **opt)
        )
        start += width
    ops.append(
        _tp_end[(256 * last // drain,)](
            t, w, remote, out, last, drain, bits, num_warps=4, enable_fp_fusion=False
        )
    )
    pair.fence()
    ops.append(_tp_finish[(16384,)](own, out, first, last, bits, num_warps=4))
    if info is not None:
        info.update(
            {
                i: dict(reg=k.n_regs, spill=k.n_spills, shared=k.metadata.shared)
                for i, k in enumerate(ops)
            }
        )
    return (out, t) if retain else out


# Private to one TP pair in the two-worker engine. Reused outside graph capture.
pair_slots = None


class Partials:
    def __init__(self, args):
        self.args = args
        self.device = args[0].device
        self.proof = None

    def execute(self, group, weights, config, verify, bits=2):
        global pair_slots
        from peer_combine import Pair

        if pair_slots is None:
            if (
                torch.cuda.is_current_stream_capturing()
                or torch.cuda.device_count() != 2
            ):
                raise RuntimeError(
                    "Column exchange requires prefill outside graph capture on a single TP pair"
                )
            pair_slots = Pair(group.device_group, words=column_words(bits))
        assert (
            pair_slots.group is group.device_group
            and pair_slots.rank == group.rank_in_group
        )
        assert (self.proof is not None) == verify
        y = run(pair_slots, self.args, weights, config, retain=verify, bits=bits)
        if verify:
            import mlp_panel

            args, detail, top, step = self.proof
            result, t = y
            mlp_panel.pre(args, (*detail, t), top, step)
            return result
        return y
