"""Probe reduced K-loop synchronization and activation fan-out on 910C."""

import json
import torch
import torch_npu
import numpy as np
import triton
import triton.language as tl

from kernels import _unpack_w4
from projection_data import pack_w4_channel_pairs


@triton.jit
def _cube_split(A, P, Parts, M: tl.constexpr, N: tl.constexpr, S: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    ms = tl.program_id(0) * BM + tl.arange(0, BM)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    sp = tl.program_id(2)
    ks = sp * (3072 // S) + tl.arange(0, BK)
    a_ptrs = A + ms[:, None] * 3072 + ks[None, :]
    b_ptrs = P + (ks[:, None] * N + ns[None, :]) // 2
    b_offsets = tl.arange(0, BN // 2)[None, :]
    b_ptrs = P + ks[:, None] * (N // 2) + tl.program_id(1) * (BN // 2) + b_offsets
    acc = tl.full((BM, BN), 0, tl.int32)
    for _ in range(3072 // S // BK):
        a = tl.load(a_ptrs, ms[:, None] < M, other=0)
        b = _unpack_w4(tl.load(b_ptrs))
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptrs += BK
        b_ptrs += BK * (N // 2)
    tl.store(Parts + (ms[:, None] * S + sp) * N + ns[None, :], acc, ms[:, None] < M)


@triton.jit
def _reduce(Parts, Raw, S: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    p = Parts + row * S * N + col
    z = tl.full((B,), 0, tl.int32)
    for _ in range(S):
        z += tl.load(p, col < N, other=0)
        p += N
    tl.store(Raw + row * N + col, z, col < N)


torch.npu.set_device(0)
rng = np.random.default_rng(58)
weights = rng.integers(-7, 8, (8192, 3072), dtype=np.int8)
activation = rng.integers(-128, 128, (64, 3072), dtype=np.int8)
for m, n in ((1, 3072), (1, 8192), (64, 3072), (64, 8192)):
    a = torch.from_numpy(activation[:m]).npu()
    p = torch.from_numpy(pack_w4_channel_pairs(weights[:n])).npu()
    raw = torch.empty((m, n), dtype=torch.int32, device="npu")
    ref = activation[:m].astype(np.float64) @ weights[:n].astype(np.float64).T
    bm = 16 if m == 1 else 64
    for s, bn, bk, cv in ((6, 64, 128, True), (6, 64, 128, False),
                          (12, 64, 128, False), (6, 64, 256, False),
                          (3, 64, 256, False), (6, 128, 128, False),
                          (3, 128, 256, False), (3, 32, 512, False)):
        part = torch.empty((m, s, n), dtype=torch.int32, device="npu")
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), s)
        report = {"m": m, "n": n, "s": s, "tile": [bm, bn, bk], "cv": cv}
        try:
            def launch():
                _cube_split[grid](a, p, part, m, n, s, bm, bn, bk, multibuffer=False,
                                  enable_dynamic_cv_pipeline=cv)
                _reduce[(m, triton.cdiv(n, 512))](part, raw, s, n, 512)
            launch()
            report["mismatches"] = int(np.count_nonzero(raw.cpu().numpy() != ref))
            if report["mismatches"] == 0:
                st = torch.npu.Stream()
                with torch.npu.stream(st):
                    launch()
                st.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=st):
                    for _ in range(24):
                        launch()
                raw.zero_()
                graph.replay()
                torch.npu.synchronize()
                report["graph_mismatches"] = int(np.count_nonzero(raw.cpu().numpy() != ref))
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                report["graph_us"] = start.elapsed_time(end) * 1000 / 24
        except Exception as exc:
            lines = str(exc).splitlines()
            report["error"] = [line for line in lines if "error:" in line][-1:] or lines[-1:]
        print(json.dumps(report), flush=True)
