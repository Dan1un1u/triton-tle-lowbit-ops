"""Isolate QKV tile dispatch order on the BW1000 shared 8 MiB L2."""

import argparse
import json
from pathlib import Path
import re
import statistics

import torch
import triton
import triton.language as tl
from triton.runtime.errors import HSACOError

from lowbit_ops.backends.hygon_bw1000.gemm import scaled_projection
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.backends.hygon_bw1000.production.projection_qkv_probe import full_reference
from lowbit_ops.ops.gemm.kernels import _scaled_gemm_tile


@triton.jit
def _rectangular_dispatch(
    X, W, SA, SW, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GM: tl.constexpr, GN: tl.constexpr, INNER: tl.constexpr, OUTER: tl.constexpr,
):
    p = tl.program_id(0)
    tm: tl.constexpr = M // BM
    tn: tl.constexpr = N // BN
    tl.static_assert(tm % GM == 0 and tn % GN == 0)
    group = p // (GM * GN)
    inner = p % (GM * GN)
    if OUTER == 0:
        group_m = group // (tn // GN)
        group_n = group % (tn // GN)
    else:
        group_n = group // (tm // GM)
        group_m = group % (tm // GM)
    if INNER == 0:
        row = inner % GM
        col = inner // GM
    else:
        row = inner // GN
        col = inner % GN
    tile = (group_m * GM + row) * tn + group_n * GN + col
    _scaled_gemm_tile(
        X, W, SA, SW, Out, tile,
        M, N, K, K, 1, K, 1, N, 1,
        BM, BN, BK, True,
    )


# Keep the matrix operands and epilogue identical to the current projection.
CONFIGS = (
    (4, 40, 0, 0, 0), (4, 40, 0, 0, 2), (4, 40, 0, 0, 3),
    (4, 20, 0, 0, 0), (4, 10, 0, 0, 0), (4, 8, 0, 0, 0),
    (4, 5, 0, 0, 0), (4, 4, 0, 0, 0), (4, 2, 0, 0, 0),
    (4, 20, 1, 0, 0), (4, 10, 1, 0, 0), (4, 8, 1, 0, 0),
    (4, 20, 0, 1, 0), (4, 10, 0, 1, 0), (4, 8, 0, 1, 0),
    (2, 40, 0, 0, 0), (2, 20, 0, 0, 0), (2, 10, 0, 0, 0),
    (8, 20, 0, 0, 0), (8, 10, 0, 0, 0), (8, 5, 0, 0, 0),
    (16, 5, 0, 0, 0), (16, 5, 0, 1, 0), (8, 10, 1, 1, 0),
)


def compare(x, w, a, b, sa, sw, expected, config, rounds):
    gm, gn, inner, outer, waves = config
    m, k = x.shape
    n = w.shape[0]
    base, old, out = (torch.empty_like(expected) for _ in range(3))

    def fp16():
        return torch.mm(a, b.T, out=base)

    def control():
        return scaled_projection(x, w, sa, sw, output_dtype=expected.dtype, out=old)

    def launch():
        options = {"waves_per_eu": waves} if waves else {}
        return _rectangular_dispatch[(m // 128 * (n // 128),)](
            x, w, sa, sw, out, m, n, k, 128, 128, 128, gm, gn, inner, outer,
            num_warps=8, num_stages=2, enable_fp_fusion=False, **options,
        )

    def candidate():
        launch()
        return out

    raw, _ = paired(dict(fp16=fp16, control=control, candidate=candidate), burst=8, rounds=rounds)
    if not torch.equal(out, old):
        raise RuntimeError("Tile scheduling changed GEMM output")
    raw["l2"] = validate(str(config), out, expected)
    raw["bitwise_matches_control"] = True
    raw["config"] = config
    raw["elements"] = out.numel()
    kernel = launch()
    asm = kernel.asm.get("amdgcn", "")
    raw["compiled"] = {
        "lds_bytes": kernel.metadata.shared,
        "vgpr": kernel.n_regs,
        "spills": kernel.n_spills,
        "static_int8_mmac": len(re.findall(r"\bv_mmac_.*_i8\b", asm)),
    }
    if not raw["compiled"]["static_int8_mmac"]:
        raise RuntimeError("No native INT8 MMAC")
    timings = raw["median_us"]
    raw["speedup"] = timings["fp16"] / timings["candidate"]
    return raw


def build(seed):
    m, n, k = 8192, 5120, 2048
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randint(-76, 77, (m, k), device=DEVICE, generator=gen, dtype=torch.int8)
    w = torch.randint(-75, 76, (n, k), device=DEVICE, generator=gen, dtype=torch.int8)
    sa = torch.rand(m, device=DEVICE, generator=gen) * .012 + .013
    sw = torch.rand(n, device=DEVICE, generator=gen) * .012 + .013
    x[0].zero_()
    w[0].zero_()
    a, b = (x.float() * sa[:, None]).half(), (w.float() * sw[:, None]).half()
    return x, w, a, b, sa, sw, full_reference(x, w, sa, sw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    rows = build(7831)
    data = {"tuning": {}, "confirmation": {}}

    def save():
        args.out.write_text(json.dumps(data, indent=2) + "\n")

    for config in CONFIGS:
        key = "-".join(map(str, config))
        try:
            result = compare(*rows, config, rounds=9)
        except (RuntimeError, ValueError, triton.CompilationError, HSACOError) as error:
            result = {"error": str(error)[-2500:]}
        data["tuning"][key] = result
        save()
        print("BW1000_QKV_DISPATCH", key, {k: v for k, v in result.items() if k != "samples_us"}, flush=True)

    valid = [key for key, row in data["tuning"].items() if "speedup" in row]
    if not valid:
        raise RuntimeError("No valid QKV tile dispatch")
    picked = sorted(valid, key=lambda key: data["tuning"][key]["median_us"]["candidate"])[:2]
    confirm = build(14989)
    for key in picked:
        config = data["tuning"][key]["config"]
        runs = [compare(*group, config, rounds=15) for group in (confirm, rows)]
        data["confirmation"][key] = {
            "runs": runs, "ratio_median": statistics.median(run["speedup"] for run in runs),
        }
        save()
        print("BW1000_QKV_DISPATCH_CONFIRMED", key, [r["median_us"] for r in runs], flush=True)


if __name__ == "__main__":
    main()
