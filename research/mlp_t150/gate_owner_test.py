"""Gate/Up tail redistribution oracle. No live feature transfer in this timing.

Pack all rows in advance. A transaction computes a single contiguous expert
range of either input partition, including rows from a peer owner when needed.
Check every output with the owner-local kernel. The 'full' descriptor uses
exactly the same routing work as the original with the general descriptor.
"""

from functools import partial

import torch
import triton
import triton.language as tl

import mlp_kernels as mk
import micro as m
import seq_tiles_test as fixtures
from gate_ownership import portions, costs


@triton.jit
def _compute(X, W, S, U, Y, e, lo, hi, col, M: tl.constexpr):
    first = tl.minimum(lo, 98304 - M)
    val = mk._dot_twins(X, W, S, U, e, first, col, M, 64, 2, 98304)
    r = first + tl.arange(0, M)
    out = Y + (r[:, None] * 384 + (col * 128 + tl.arange(0, 128))[None, :])
    tl.store(out, val, ((r >= lo) & (r < hi))[:, None])


@triton.jit
def _owner(X, A, B, S, U, V, Task, Y):
    pid = tl.program_id(0)
    p = Task + (pid // 3) * 4
    e = tl.load(p)
    if e < 128:
        lo = tl.load(p + 1)
        hi = tl.load(p + 2)
        part = tl.load(p + 3)
        if part == 0:
            w = A
            u = U
        else:
            w = B
            u = V
        if hi - lo <= 128:
            _compute(X, w, S, u, Y, e, lo, hi, pid % 3, 128)
        else:
            _compute(X, w, S, u, Y, e, lo, hi, pid % 3, 256)


def plan(cases, rank, counts, policy, hot):
    local = cases[rank]
    peer = cases[1 - rank]
    moves = portions(*counts, policy)
    local_offset = 0
    peer_offset = 0
    inputs = []
    wanted = []
    tasks = []
    n = 0
    for i, (a, b) in enumerate(zip(counts[rank], counts[1 - rank])):
        send = moves[i][1 - rank]
        receive = moves[i][rank]
        todo = [[], []]
        for part in (0, 1):
            # Process owned input rows first. Peer receives only a tail of one partition.
            k = a if part == rank else a - receive
            spans = [(rank, local_offset, k)]
            if part == rank and send:
                spans.append((peer.rank, peer_offset + b - send, send))
            base = n
            for side, offset, length in spans:
                if not length:
                    continue
                inputs.extend(
                    range(side * 32768 + offset, side * 32768 + offset + length)
                )
                row = side * 65536 + part * 32768 + offset
                wanted.extend(range(row, row + length))
                n += length
            for start in range(base, n, 256):
                todo[part].append((i, start, n, part))
        for j in range(max(map(len, todo))):
            for side in todo:
                if j < len(side):
                    tasks.append(side[j])
        local_offset += a
        peer_offset += b
    detail = costs(*counts, policy)[rank]
    assert detail["actual"] == n <= 98304
    assert detail["projected_tiles"] == len(tasks) <= 640
    # Include a fixed upper-bound launch to avoid using a host-visible row count.
    tasks.extend([(128, 0, 0, 0)] * (640 - len(tasks)))
    device = local.x.device
    ix = torch.tensor(inputs, dtype=torch.long, device=device)
    ref = torch.tensor(wanted, dtype=torch.long, device=device)
    xt, st, zt = hot
    x = torch.zeros((98304, 2048), device=device, dtype=local.x.dtype)
    s = torch.zeros((98304,), device=device, dtype=local.s.dtype)
    x[:n] = xt.index_select(0, ix)
    s[:n] = st.index_select(0, ix)
    task = torch.tensor(tasks, dtype=torch.int32, device=device)
    expected = zt.index_select(0, ref)

    def run(meta=None):
        out = torch.empty_like(expected)
        compiled = _owner[(640 * 3,)](
            x,
            local.a[0],
            local.b[0],
            s,
            local.a[1],
            local.b[1],
            task,
            out,
            num_warps=8,
            num_stages=2,
            enable_fp_fusion=False,
        )
        if meta is not None:
            meta.update(
                detail,
                registers=compiled.n_regs,
                spill=compiled.n_spills,
                smem=compiled.metadata.shared,
            )
        return out

    return run, expected


def test(cases, rank, a):
    counts = [x.sizes.tolist() for x in cases]
    local = cases[rank]
    hot = [
        torch.cat([getattr(x, k).reshape(-1, *getattr(x, k).shape[1:]) for x in cases])
        for k in ("x", "s", "z")
    ]
    hot[1] = hot[1].flatten()
    hot[2] = hot[2].reshape(-1, 384)
    base = partial(fixtures.gate, local, (256, -1, 8, 2, 0))
    assert torch.equal(base().view(torch.int16), local.z.view(torch.int16))
    all_runs = {"reference": base}
    meta = {}
    for name in a.policies.split(","):
        f, expected = plan(cases, rank, counts, name, hot)
        item = meta.setdefault(name, {})
        actual = f(item)
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16)), name
        all_runs[name] = f
    perf = m.paired(all_runs, a.repeats)
    print(
        "OWNER",
        rank,
        local.chunk,
        {name: round(v["ms"], 5) for name, v in perf.items()},
        flush=True,
    )
    return dict(
        rank=rank,
        chunk=local.chunk,
        layer=local.layer,
        bench=perf,
        partition=meta,
        bitwise=True,
    )


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--policies", default="full,hot96,hot80,hot64,hot48,unique,tails")
    args = p.parse_args()
    rows = []
    with torch.inference_mode():
        for ch in map(int, args.chunks.split(",")):
            cases = [fixtures.case(i, ch) for i in (0, 1)]
            for rank in (0, 1):
                rows.append(test(cases, rank, args))
                m.dump(rows)
