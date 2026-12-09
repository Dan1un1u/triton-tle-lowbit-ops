"""Measure prepacked INT8 K panels while retaining Triton block-pointer pipelining."""

import argparse
import json
from pathlib import Path
import re
import statistics

import torch
import triton
import triton.language as tl
from triton.runtime.errors import HSACOError, OutOfResources

from lowbit_ops.backends.hygon_bw1000.gemm import scaled_projection
from lowbit_ops.backends.hygon_bw1000.production.bench_five import paired, validate
from lowbit_ops.backends.hygon_bw1000.production.qkv_rect_dispatch_probe import build


@triton.jit
def _panel_gemm(
    X, W, SX, SW, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GM: tl.constexpr, GN: tl.constexpr, PACKED_X: tl.constexpr, PACKED_W: tl.constexpr,
):
    index = tl.program_id(0)
    nt: tl.constexpr = N // BN
    tl.static_assert((M // BM) % GM == 0 and nt % GN == 0)
    group = index // (GM * GN)
    local = index % (GM * GN)
    first_m = (group // (nt // GN) * GM + local % GM) * BM
    first_n = (group % (nt // GN) * GN + local // GM) * BN
    if PACKED_X:
        a = tl.make_block_ptr(X, (K // BK * M, BK), (BK, 1), (first_m, 0), (BM, BK), (1, 0))
    else:
        a = tl.make_block_ptr(X, (M, K), (K, 1), (first_m, 0), (BM, BK), (1, 0))
    if PACKED_W:
        b = tl.make_block_ptr(W, (BK, K // BK * N), (1, BK), (0, first_n), (BK, BN), (0, 1))
    else:
        b = tl.make_block_ptr(W, (K, N), (1, K), (0, first_n), (BK, BN), (0, 1))
    total = tl.zeros((BM, BN), tl.int32)
    for _ in tl.range(K // BK):
        total = tl.dot(tl.load(a), tl.load(b), total, out_dtype=tl.int32)
        if PACKED_X:
            a = tl.advance(a, (M, 0))
        else:
            a = tl.advance(a, (0, BK))
        if PACKED_W:
            b = tl.advance(b, (0, N))
        else:
            b = tl.advance(b, (BK, 0))
    i = first_m + tl.arange(0, BM)
    j = first_n + tl.arange(0, BN)
    value = total.to(tl.float32) * tl.load(SX + i)[:, None] * tl.load(SW + j)[None, :]
    tl.store(Y + i[:, None] * N + j[None, :], value)


# M, N, K block sizes, warps/stages/kpack, row and column group, activation and weight packing.
CONFIGS = (
    (128, 128, 128, 8, 2, 1, 16, 5, False, False),
    (128, 128, 128, 8, 2, 1, 16, 5, False, True),
    (128, 128, 128, 8, 2, 1, 16, 5, True, True),
    (128, 128, 128, 8, 2, 1, 16, 5, True, False),
    (128, 128, 64, 8, 2, 2, 16, 5, False, True),
    (128, 128, 64, 8, 2, 2, 16, 5, True, True),
    (128, 128, 64, 4, 2, 2, 16, 5, False, True),
    (128, 256, 64, 8, 2, 2, 16, 5, False, True),
    (256, 128, 64, 8, 2, 2, 8, 10, False, True),
    (256, 256, 64, 8, 2, 2, 4, 5, False, True),
    (256, 256, 64, 8, 2, 2, 4, 5, True, True),
    (256, 256, 128, 8, 1, 1, 4, 5, False, True),
)


def panel(x, bk):
    return x.view(x.shape[0], x.shape[1] // bk, bk).transpose(0, 1)


def compare(data, config, rounds, dtype=torch.float16):
    x, w, xf, wf, xs, ws, expected = data
    if dtype == torch.bfloat16:
        xf, wf = (x.float() * xs[:, None]).bfloat16(), (w.float() * ws[:, None]).bfloat16()
        left, right = x.split(1024, dim=1)
        wleft, wright = w.split(1024, dim=1)
        integer = torch.mm(left.float(), wleft.float().T).int()
        integer.add_(torch.mm(right.float(), wright.float().T).int())
        expected = (integer.float() * xs[:, None] * ws).bfloat16()
    bm, bn, bk, warps, stages, kpack, gm, gn, pack_x, pack_w = config
    act = panel(x, bk).contiguous() if pack_x else x
    weight = panel(w, bk).contiguous() if pack_w else w
    m, k = x.shape
    n = w.shape[0]
    fp, ctl, result = (torch.empty_like(expected) for _ in range(3))

    def fp16():
        return torch.mm(xf, wf.T, out=fp)

    def control():
        return scaled_projection(x, w, xs, ws, output_dtype=dtype, out=ctl)

    def launch():
        return _panel_gemm[(m // bm * (n // bn),)](
            act, weight, xs, ws, result, m, n, k, bm, bn, bk, gm, gn, pack_x, pack_w,
            num_warps=warps, num_stages=stages, kpack=kpack, enable_fp_fusion=False,
        )

    def candidate():
        launch()
        return result

    def with_pack():
        act.copy_(panel(x, bk))
        return candidate()

    arms = dict(floating=fp16, control=control, candidate=candidate)
    if pack_x:
        arms["including_activation_pack"] = with_pack
    out, _ = paired(arms, burst=8, rounds=rounds)
    if not torch.equal(candidate(), ctl):
        raise RuntimeError("Panel packing changed the same-precision projection")
    out["l2"] = validate(str(config), result, expected)
    out["bitwise_matches_control"] = True
    out["elements"] = result.numel()
    out["config"] = config
    out["dtype"] = str(dtype)
    kernel = launch()
    asm = kernel.asm.get("amdgcn", "")
    out["compiled"] = {
        "lds_bytes": kernel.metadata.shared, "vgpr": kernel.n_regs, "spills": kernel.n_spills,
        "static_int8_mmac": len(re.findall(r"\bv_mmac_.*_i8\b", asm)),
        "static_global_loads": len(re.findall(r"\b(?:global|buffer)_load_\w+", asm)),
    }
    if not out["compiled"]["static_int8_mmac"]:
        raise RuntimeError("No native INT8 MMAC")
    timing = out["median_us"]
    out["speedup"] = timing["floating"] / timing["candidate"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    a = build(14789)
    result = {"tuning": {}, "confirmed": {}, "bf16": {}}

    def save():
        args.out.write_text(json.dumps(result, indent=2) + "\n")

    for idx, config in enumerate(CONFIGS):
        try:
            row = compare(a, config, rounds=9)
        except (RuntimeError, ValueError, triton.CompilationError, HSACOError, OutOfResources) as error:
            row = {"config": config, "error": str(error)[-2600:]}
        result["tuning"][str(idx)] = row
        print("QKV_PANEL_PTR", idx, {k:v for k,v in row.items() if k != "samples_us"}, flush=True)
        save()
    best = sorted((k for k,v in result["tuning"].items() if "speedup" in v),
                  key=lambda k: result["tuning"][k]["median_us"]["candidate"])[:3]
    b = build(16091)
    for k in best:
        settings = CONFIGS[int(k)]
        runs = [compare(data, settings, rounds=15) for data in (a,b)]
        result["confirmed"][k] = dict(runs=runs, median=statistics.median(r["speedup"] for r in runs))
        result["bf16"][k] = compare(b, settings, rounds=15, dtype=torch.bfloat16)
        save()
        print("QKV_PANEL_PTR_CONFIRMED", k, [r["median_us"] for r in runs],
              result["bf16"][k]["median_us"], flush=True)


if __name__ == "__main__":
    main()
