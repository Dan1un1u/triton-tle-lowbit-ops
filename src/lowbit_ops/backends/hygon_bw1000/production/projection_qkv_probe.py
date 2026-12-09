"""Tune the real BW1000 QKV projection shape at the prepared FP16 boundary."""

import argparse
import json
from pathlib import Path
import re

import torch
import triton
from triton.runtime.errors import HSACOError

from lowbit_ops.backends.hygon_bw1000.gemm import scaled_projection
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.gemm.kernels import _scaled_gemm


CONFIGURATIONS = (
    (128, 128, 128, 8, 2, 1, 2, False),
    (128, 128, 128, 8, 2, 8, 2, False),
    (128, 128, 128, 8, 2, 16, 2, False),
    (128, 128, 128, 8, 2, 32, 2, False),
    (128, 128, 128, 8, 2, 4, 1, False),
    (128, 128, 128, 8, 2, 4, 2, True),
    (256, 128, 64, 8, 2, 4, 2, False),
    (256, 128, 128, 8, 2, 4, 2, False),
    (128, 256, 64, 8, 2, 4, 2, False),
    (128, 256, 128, 8, 2, 4, 2, False),
    (64, 256, 128, 8, 2, 8, 2, False),
    (256, 64, 128, 8, 2, 4, 2, False),
)

VENDOR_TILE_CONFIGURATIONS = (
    (128, 128, 128, 8, 2, 4, 1, False),
    (256, 256, 128, 8, 1, 1, 1, False),
    (256, 256, 128, 8, 1, 4, 1, False),
    (256, 256, 64, 8, 1, 1, 1, False),
    (256, 256, 64, 8, 2, 1, 1, False),
    (256, 256, 64, 8, 2, 4, 1, False),
    (256, 256, 64, 8, 2, 4, 2, False),
    (256, 256, 32, 8, 2, 1, 1, False),
    (256, 256, 64, 16, 1, 1, 1, False),
    (256, 256, 128, 16, 1, 1, 1, False),
)


def full_reference(x, w, row_scale, weight_scale):
    # Each reduction contains at most 1024 exact INT8 products, whose
    # absolute sum fits in the FP32 integer mantissa. Sum all blocks
    # as INT32 before applying the prescribed scale order.
    chunks = zip(x.split(1024, dim=1), w.split(1024, dim=1), strict=True)
    first_x, first_w = next(chunks)
    acc = torch.mm(first_x.float(), first_w.float().T).to(torch.int32)
    for a, b in chunks:
        acc.add_(torch.mm(a.float(), b.float().T).to(torch.int32))
    return (acc.float() * row_scale[:, None] * weight_scale).half()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vendor-tiles", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    m, n, k = 8192, 5120, 2048
    gen = torch.Generator(device=DEVICE).manual_seed(7831)
    x = torch.randint(-76, 77, (m, k), device=DEVICE, generator=gen, dtype=torch.int8)
    w = torch.randint(-75, 76, (n, k), device=DEVICE, generator=gen, dtype=torch.int8)
    row_scale = torch.rand(m, device=DEVICE, generator=gen) * .012 + .013
    weight_scale = torch.rand(n, device=DEVICE, generator=gen) * .012 + .013
    x[0].zero_()
    w[0].zero_()
    a, b = (x.float() * row_scale[:, None]).half(), (w.float() * weight_scale[:, None]).half()
    expected = full_reference(x, w, row_scale, weight_scale)
    vendor_out, base_out, out = (torch.empty_like(expected) for _ in range(3))

    def vendor():
        return torch.mm(a, b.T, out=vendor_out)

    def control():
        return scaled_projection(x, w, row_scale, weight_scale, output_dtype=torch.float16, out=base_out)

    results = {}
    configurations = VENDOR_TILE_CONFIGURATIONS if args.vendor_tiles else CONFIGURATIONS
    for bm, bn, bk, warps, stages, grouping, kpack, peel in configurations:
        def launch():
            return _scaled_gemm[(m // bm * (n // bn),)](
                x, w, row_scale, weight_scale, out,
                m, n, k, *x.stride(), *w.stride(), *out.stride(),
                bm, bn, bk, False, full_tiles=True, peel_k_tail=peel, group_m=grouping,
                num_warps=warps, num_stages=stages, kpack=kpack, enable_fp_fusion=False,
            )

        def candidate():
            launch()
            return out

        name = f"m{bm}-n{bn}-k{bk}-w{warps}-s{stages}-g{grouping}-pack{kpack}-peel{int(peel)}"
        try:
            record, outputs = paired({"fp16": vendor, "selected": control, "candidate": candidate}, burst=6, rounds=7)
            record["l2"] = validate(name, outputs["candidate"], expected)
            record["selected_l2"] = validate("selected", outputs["selected"], expected)
            record["same_selected"] = torch.equal(outputs["candidate"], outputs["selected"])
            record["elements"] = expected.numel()
            record["speedup"] = record["median_us"]["fp16"] / record["median_us"]["candidate"]
            record["selected_speedup"] = record["median_us"]["fp16"] / record["median_us"]["selected"]
            if args.vendor_tiles:
                kernel = launch()
                asm = kernel.asm.get("amdgcn", "")
                record["compiled"] = {
                    "shared_bytes": getattr(kernel.metadata, "shared", None),
                    "vgpr": getattr(kernel, "n_regs", None),
                    "spills": getattr(kernel, "n_spills", None),
                    "static_int8_mmac": len(re.findall(r"\bv_mmac_.*_i8\b", asm)),
                    "static_lds_reads": len(re.findall(r"\bds_read_\w+", asm)),
                    "static_lds_writes": len(re.findall(r"\bds_write_\w+", asm)),
                }
        except (RuntimeError, ValueError, triton.CompilationError, HSACOError) as error:
            record = {"error": str(error)}
        results[name] = record
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print("BW1000_QKV_TILE", name, json.dumps({k:v for k,v in record.items() if k != "samples_us"}), flush=True)


if __name__ == "__main__":
    main()
