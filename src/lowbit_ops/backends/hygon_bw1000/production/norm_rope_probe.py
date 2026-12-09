"""Measure the existing Q/K norm and RoPE stages against a fused kernel."""

import argparse
import json
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

from lowbit_ops.backends.hygon_bw1000.qk_norm_rope import normalize_and_rotate_qk
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.rmsnorm.kernels import rmsnorm_heads_bf16


def reference_head(x, weight, eps, cos, sin, round_products):
    x32 = x.float()
    inv_rms = (x32.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    unit = (x32 * inv_rms).to(torch.bfloat16).float()
    left, right = (unit * weight.float()).to(torch.bfloat16).float().chunk(2, dim=-1)
    products = [left * cos, right * sin, right * cos, left * sin]
    if round_products:
        products = [x.to(torch.bfloat16).float() for x in products]
    lo = products[0] - products[1]
    hi = products[2] + products[3]
    return torch.cat((lo, hi), -1).to(torch.bfloat16).flatten(1)


def measure(tokens, rotary):
    g = torch.Generator(device=DEVICE).manual_seed(12345 + tokens)
    src = torch.randn((tokens, 5120), device=DEVICE, dtype=torch.bfloat16, generator=g)
    src[0, :128].zero_()
    src[0, 4096:4224].zero_()
    query_weight = torch.randn((128,), device=DEVICE, dtype=torch.bfloat16, generator=g) * .2 + 1
    key_weight = torch.randn((128,), device=DEVICE, dtype=torch.bfloat16, generator=g) * .2 + 1
    positions = torch.arange(32768 - tokens, 32768, device=DEVICE)
    eps = 1e-6

    def current():
        q = src[:, :4096].view(tokens, 32, 128)
        k = src[:, 4096:4608].view(tokens, 4, 128)
        q = rmsnorm_heads_bf16(q, query_weight, eps).flatten(1)
        k = rmsnorm_heads_bf16(k, key_weight, eps).flatten(1)
        return rotary.forward_hip(positions, q, k)

    def fused(tile, warps, round_products):
        return normalize_and_rotate_qk(
            src, query_weight, key_weight, positions, rotary.cos_sin_cache, eps, eps,
            head_tile=tile, num_warps=warps, round_products=round_products,
        )

    cos, sin = rotary.cos_sin_cache.index_select(0, positions).float().unsqueeze(1).chunk(2, dim=-1)
    settings = [(1, 1), (2, 1), (4, 2)] if tokens == 1 else [(4, 2), (8, 4), (16, 4)]
    expected = {
        round_products: (
            reference_head(src[:, :4096].view(tokens, 32, 128), query_weight, eps, cos, sin, round_products),
            reference_head(src[:, 4096:4608].view(tokens, 4, 128), key_weight, eps, cos, sin, round_products),
        )
        for round_products in (True, False)
    }
    result = {}
    for tile, warps, round_products in [
        (tile, warps, rounding) for tile, warps in settings for rounding in (True, False)
    ]:
        name = f"head{tile}-wave{warps}-round-products{int(round_products)}"
        timing, values = paired(
            {"current": current, "candidate": lambda: fused(tile, warps, round_products)},
            burst=20 if tokens == 1 else 4,
        )
        timing["layout"] = dict(head_tile=tile, num_warps=warps, round_products=round_products)
        timing["pytorch_l2"] = {
            variant: {head: validate(f"{variant} {head}", actual, reference)
                      for head, actual, reference in zip(("q", "k"), values[variant], expected[round_products])}
            for variant in ("current", "candidate")
        }
        timing["current_l2"] = {
            head: validate(f"{name} {head} current", actual, reference)
            for head, actual, reference in zip(("q", "k"), values["candidate"], values["current"])
        }
        timing["bitwise_current"] = all(
            torch.equal(actual, reference)
            for actual, reference in zip(values["candidate"], values["current"])
        )
        timing["speedup"] = timing["median_us"]["current"] / timing["median_us"]["candidate"]
        result[name] = timing
        print("NORM_ROPE", tokens, name, timing["median_us"], timing["speedup"],
              timing["current_l2"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=(1, 8192))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with set_current_vllm_config(VllmConfig()):
        rotary = RotaryEmbedding(
            head_size=128, rotary_dim=128, max_position_embeddings=32896,
            base=10000000, is_neox_style=True, dtype=torch.bfloat16,
        ).to(DEVICE)
        output = {"rope_aiter": rotary.use_aiter, "samples": {}}
        for tokens in args.tokens:
            output["samples"][str(tokens)] = measure(tokens, rotary)
            args.out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
