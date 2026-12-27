"""Isolate the effect of the destination address on the same generated code.

One sender, two otherwise idle dies. No collective. Only the pointer to a
private 8 MiB destination changes. Device-event times are microbenchmarks, not
a measurement of the bidirectional steady state. Never profile a live service.
"""

import ctypes as C
from contextlib import contextmanager
import json
from pathlib import Path
import torch
import micro as m
import order
import seq_path as sp
import seq_interleave as si
import seq_push as push
from peer_combine import Buffer, require


@contextmanager
def payload(rank, other):
    dev = 1 - rank if other else rank
    lib = C.CDLL("libcudart.so")
    addr = C.c_void_p()
    n = 8388608
    with torch.cuda.device(dev):
        require(lib.cudaMalloc(C.byref(addr), C.c_size_t(n)))

    def fetch():
        torch.cuda.synchronize(rank)
        data = torch.empty(n, dtype=torch.uint8)
        with torch.cuda.device(dev):
            require(
                lib.cudaMemcpy(
                    C.c_void_p(data.data_ptr()), addr, C.c_size_t(n), C.c_int(2)
                )
            )
        return data

    try:
        yield Buffer(addr.value, torch.device("cuda", rank)), fetch
    finally:
        torch.cuda.synchronize(rank)
        with torch.cuda.device(dev):
            require(lib.cudaFree(addr))


def test(rank, ch, args):
    c = m.load(rank, ch)

    def pars(a):
        return a.w13_weight, a.w13_weight_scale, a.w2_weight, a.w2_weight_scale

    sides = [None] * 2
    sides[rank] = pars(c)
    sides[1 - rank] = pars(m.load(1 - rank, ch))
    u, b = sides
    assert torch.equal(u[3], b[3])
    x = c.ids.view(2, 4096, 8)[rank]
    w = c.weights.view(2, -1)[rank]
    _, ix, _, (_, dp) = order.sort(x, 256, 1, True, 1, True, False)
    _, _, _, q, s, y, r = sp.selected(c.codes, c.scales, c.ids, rank, u, b, True, True)
    assert torch.equal(ix, r)
    t = torch.empty_like(y)
    local = torch.empty((4096, 2048), device=t.device, dtype=t.dtype)
    h = torch.empty((2359296,), device=t.device, dtype=torch.uint8)
    a = (q, u[2], b[2], s, u[3], r, t, *dp)
    opts = dict(num_warps=8, num_stages=2, enable_fp_fusion=False)

    def first():
        return si._piece[(1536,)](*a, 0, 1024, **opts)

    def second():
        return si._piece[(1536,)](*a, 1024, 1024, **opts)

    def flush(peer, offset, rows=128, warps=8):
        return si._drain[(131072 // rows,)](
            t,
            w,
            h,
            peer,
            local,
            offset,
            1024,
            rows,
            num_warps=warps,
            enable_fp_fusion=False,
        )

    def weave(peer):
        return si._weave[(2560,)](*a, w, h, peer, local, 1024, 1024, 128, 1, 1, **opts)

    def sequential(peer):
        flush(peer, 0)
        second()

    def chain(peer):
        first()
        weave(peer)
        flush(peer, 1024, 16, 4)

    def legacy(peer):
        return push._send[(16384,)](
            t, w, h, peer, local, 16, True, 1, num_warps=4, enable_fp_fusion=False
        )

    with payload(rank, False) as (own, fetch0), payload(rank, True) as (peer, fetch1):
        t.copy_(y)
        legacy(own)
        gold_lo = fetch0()
        gold_hi = h.clone()
        gold_val = local.clone()

        def verify():
            for ptr, read in ((own, fetch0), (peer, fetch1)):
                for op in (legacy, chain):
                    t.copy_(y) if op is legacy else t.zero_()
                    h.fill_(7)
                    local.fill_(9.0)
                    op(ptr)
                    assert torch.equal(t.view(torch.int16), y.view(torch.int16))
                    assert torch.equal(read(), gold_lo)
                    assert torch.equal(gold_hi, h)
                    assert torch.equal(
                        gold_val.view(torch.int16), local.view(torch.int16)
                    )

        verify()
        ops = {"second": second, "first": first}
        for tag, p in (("same", own), ("peer", peer)):
            ops[tag + "_tx"] = lambda p=p: flush(p, 0)
            ops[tag + "_drain"] = lambda p=p: flush(p, 1024, 16, 4)
            ops[tag + "_serial"] = lambda p=p: sequential(p)
            ops[tag + "_overlap"] = lambda p=p: weave(p)
            ops[tag + "_all"] = lambda p=p: chain(p)
            ops[tag + "_send"] = lambda p=p: legacy(p)
        counters = args.profile
        if counters:
            from hashlib import sha256

            proc = [
                ops[k]
                for k in (
                    "second",
                    "same_tx",
                    "peer_tx",
                    "same_overlap",
                    "peer_overlap",
                    "same_send",
                    "peer_send",
                )
            ]
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            kernels = [fn() for fn in proc]
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            result = dict(
                binary=[sha256(obj.asm["cubin"]).hexdigest() for obj in kernels]
            )
            keys = result["binary"]
            assert keys[1] == keys[2] and keys[3] == keys[4] and keys[5] == keys[6]
        else:
            from statistics import median

            keys = list(ops)
            for fn in ops.values():
                fn()
            events = []
            for i in range(args.repeats):
                j = i % len(keys)
                for k in keys[j:] + keys[:j]:
                    a0, b0 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    a0.record()
                    for _ in range(args.inner):
                        ops[k]()
                    b0.record()
                    events.append((k, a0, b0))
            torch.cuda.synchronize()
            samples = {k: [] for k in keys}
            for k, a0, b0 in events:
                samples[k].append(a0.elapsed_time(b0) / args.inner)
            times = {k: median(x) for k, x in samples.items()}
            print(
                "RESULT",
                rank,
                ch,
                {k: round(v, 4) for k, v in times.items()},
                flush=True,
            )
            result = dict(times=samples, ms=times)
        verify()
        return dict(rank=rank, chunk=ch, layer=c.layer, bitwise=True, **result)


def main():
    p = m.arguments()
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    i = args.rank
    torch.cuda.set_device(i)
    assert torch.cuda.device_count() == 2 and torch.cuda.can_device_access_peer(
        i, 1 - i
    )
    lib = C.CDLL("libcudart.so")
    status = lib.cudaDeviceEnablePeerAccess(C.c_int(1 - i), C.c_uint(0))
    if status == 704:
        lib.cudaGetLastError()
    else:
        require(status)
    rows = []
    try:
        for ch in map(int, args.chunks.split(",")):
            rows.append(test(i, ch, args))
            Path("/reports/rows.json").write_text(json.dumps(rows))
    finally:
        if status == 0:
            require(lib.cudaDeviceDisablePeerAccess(C.c_int(1 - i)))


if __name__ == "__main__":
    main()
