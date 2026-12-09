"""Tune the BF16 residual RMSNorm and optional INT8 handoff used by Qwen3."""

import argparse
import json
from pathlib import Path

import torch
from triton.runtime.errors import HSACOError
import triton

from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.rmsnorm.kernels import rmsnorm_bf16


def reference(value, residual, gain, eps):
    total = value.float() + residual.float()
    rstd = torch.rsqrt(total.square().mean(dim=-1, keepdim=True) + eps)
    normalized = ((total * rstd).bfloat16().float() * gain.float()).bfloat16()
    values = normalized.float()
    maxabs = values.abs().amax(dim=-1)
    scale = maxabs * (1.0 / 127.0)
    quant = (values / torch.where(scale > 0, scale, 1.0)[:, None]).round().clamp(-127, 127)
    return normalized, total.bfloat16(), quant.to(torch.int8), scale


def measure(rows, results):
    width, eps = 2048, 1e-6
    gen = torch.Generator(device=DEVICE).manual_seed(468 + rows)
    value = torch.randn(rows, width, device=DEVICE, dtype=torch.bfloat16, generator=gen)
    residual = torch.randn_like(value)
    gain = (torch.arange(width, device=DEVICE).float() * (.6 / width) + .7).bfloat16()
    if rows > 1:
        value[0].zero_()
        residual[0].zero_()
    expected = reference(value, residual, gain, eps)

    def run(num_warps, pack):
        out, updated, (codes, scales) = rmsnorm_bf16(
            value, gain, eps, residual=residual, quantize=True, pack_codes=pack, num_warps=num_warps,
        )
        return out, updated, codes, scales

    for warps in (1, 2, 4, 8):
        for pack in (False, True):
            name = f"waves{warps}-packed{int(pack)}"
            try:
                data, outputs = paired({"control": lambda: run(4, False), "candidate": lambda: run(warps, pack)},
                                       burst=30 if rows == 1 else 8, rounds=11)
                tested = outputs["candidate"]
                data["normalized_l2"] = validate(name + " normalized", tested[0], expected[0])
                data["residual_l2"] = validate(name + " residual", tested[1], expected[1])
                try_codes = tested[2].float() * tested[3][:, None]
                ref_codes = expected[2].float() * expected[3][:, None]
                data["int8_relative_l2"] = validate(name + " INT8 recovery", try_codes, ref_codes)
                data["scale_relative_l2"] = validate(name + " scale", tested[3], expected[3])
                data["codes_mismatched"] = int(torch.count_nonzero(tested[2] != expected[2]).item())
                if rows > 1 and any(torch.count_nonzero(item[0]).item() for item in tested):
                    raise RuntimeError("The all-zero RMSNorm row must keep zero output, code and scale")
                data["matches_control"] = [torch.equal(a, b) for a, b in
                                           zip(tested, outputs["control"], strict=True)]
                data["rows"] = rows
                data["elements"] = tested[0].numel()
            except (RuntimeError, ValueError, triton.CompilationError, HSACOError) as error:
                data = {"error": str(error)[-2000:]}
            results[name] = data
            print("RESIDUAL_NORM", rows, name, {k: v for k, v in data.items() if k != "samples_us"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    torch.manual_seed(3748)
    results = {}
    for rows in (1, 8192):
        group = results[str(rows)] = {}
        measure(rows, group)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
