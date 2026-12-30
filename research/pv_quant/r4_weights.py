"""Build TP2 packed Down shards offline from the original Qwen3 BF16 checkpoint."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch


def signs(rotation, rank):
    if rotation == "s128":
        generator = torch.Generator().manual_seed(20261220 + rank)
        return (2 * torch.randint(2, (384,), generator=generator) - 1).float()
    return torch.ones(384)


def transform(x, rotation, rank):
    if rotation == "plain":
        return x.float()
    width = {"h64": 64, "h128": 128, "s128": 128}[rotation]
    z = x.float() * signs(rotation, rank).to(x.device)
    step = 1
    while step < width:
        a, b = z.reshape(-1, 2, step).unbind(1)
        z = torch.stack((a + b, a - b), 1)
        step *= 2
    return z.reshape(x.shape) * (width**-0.5)


def quantize_pair(w, rotation):
    assert w.shape[-1] == 768
    parts = [transform(x.half(), rotation, i) for i, x in enumerate(w.chunk(2, -1))]
    scale = torch.maximum(*(x.abs().amax(-1) for x in parts)) / 7
    denom = torch.where(scale > 0, scale, 1).unsqueeze(-1)
    return [(x / denom).round().clamp(-8, 7).to(torch.int8) for x in parts], scale


def pack(q):
    e, n, k = q.shape
    packed = (
        (q[..., ::2].to(torch.int16) & 15) | ((q[..., 1::2].to(torch.int16) & 15) << 4)
    ).to(torch.uint8)
    return packed.view(e, n // 64, 64, k // 128, 64).permute(0, 1, 3, 2, 4).contiguous()


def main():
    from safetensors import safe_open

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rotation", choices=("plain", "h64", "h128", "s128"), default="h64"
    )
    args = parser.parse_args()
    out = args.out / args.rotation
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    idx = json.loads((args.model / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    with ExitStack() as stack:
        files = {}
        for layer in range(48):
            packed = [[], []]
            scales = []
            sha = hashlib.sha256()
            for start in range(0, 128, 8):
                part = []
                for e in range(start, start + 8):
                    key = f"model.layers.{layer}.mlp.experts.{e}.down_proj.weight"
                    name = idx[key]
                    if name not in files:
                        files[name] = stack.enter_context(
                            safe_open(
                                str(args.model / name), framework="pt", device="cpu"
                            )
                        )
                    part.append(files[name].get_tensor(key))
                w = torch.stack(part)
                assert w.shape == (8, 2048, 768) and w.dtype == torch.bfloat16
                sha.update(w.view(torch.uint8).numpy().tobytes())
                # Match the study: plain RTN was built on CPU. Rotated scales
                # and rounding were computed on BI-V150, where division by
                # seven can move half-way cases by one floating-point ULP.
                shard_input = w if args.rotation == "plain" else w.cuda()
                codes, scale = quantize_pair(shard_input, args.rotation)
                assert torch.isfinite(scale).all()
                for rank, q in enumerate(codes):
                    packed[rank].append(pack(q).cpu())
                scales.append(scale.cpu())
            for rank in range(2):
                torch.save(
                    dict(
                        p=torch.cat(packed[rank]),
                        s=torch.cat(scales),
                        source=sha.hexdigest(),
                        layer=layer,
                        rank=rank,
                        rotation=args.rotation,
                    ),
                    out / f"{layer}-{rank}.pt",
                )
            print("Packed layer", layer, flush=True)


if __name__ == "__main__":
    main()
