"""Count exact early-stop opportunities for the long-row NR64 fixtures."""

import argparse
import json
from pathlib import Path

import torch

from quant_attention.reference import log2_softmax_reference
from quant_attention.tensors import quantize_rows, unpack_rows


ROWS = 256
WIDTH = 32768
STOP_TOTAL = 1 << 24


def fixtures():
    rng = torch.Generator().manual_seed(20261128)
    row = torch.arange(ROWS)

    peaked = 0.125 * torch.randn((ROWS, WIDTH), generator=rng) - 16
    positions = (row * 129 + 7) % WIDTH
    peaked[row, positions] = 16
    peaked[row, (positions + 113) % WIDTH] = 12
    yield "peaked", peaked

    yield "normal", torch.randn((ROWS, WIDTH), generator=rng)
    yield "broad", torch.randn((ROWS, WIDTH), generator=rng) * 3.5

    mixed = torch.randn((ROWS, WIDTH), generator=rng)
    mixed[1::4] *= 2.5
    mixed[2::4] *= 4
    row = row[3::4]
    positions = (row * 271 + 9) % WIDTH
    mixed[row, positions] = 22
    mixed[row, (positions + 8192) % WIDTH] = 19
    yield "mixed", mixed


@torch.inference_mode()
def measure(values, bits):
    quantized = quantize_rows(values, bits)
    codes = unpack_rows(quantized).to(torch.int32)
    maximum = codes.amax(dim=1, keepdim=True)
    distance = (maximum - codes) * (quantized.scales[:, None] * 1.4426950408889634)
    exponent = (distance + 0.5).floor().clamp_max(15).to(torch.int32)
    weights = 1 << (15 - exponent)
    reference = log2_softmax_reference(quantized, nr64=True, output_dtype=torch.float16)
    zero_rows = reference.eq(0).all(dim=1)
    result = {"all_zero_rows": int(zero_rows.sum()), "tiles": {}}

    # Every unvisited weight contributes at least one. NR64 gives a zero UINT8
    # probability for every column once the lower bound reaches 2**24.
    for tile in (2048, 4096, 8192):
        blocks = weights.reshape(ROWS, WIDTH // tile, tile).sum(dim=2)
        consumed = torch.arange(1, blocks.shape[1] + 1) * tile
        proven = blocks.cumsum(dim=1) + WIDTH - consumed >= STOP_TOTAL
        assert not (proven.any(dim=1) & ~zero_rows).any()
        skipped = proven[:, :-1].sum(dim=1)
        result["tiles"][tile] = {
            "rows_proven_before_end": int(skipped.count_nonzero()),
            "total_skipped_elements": int(skipped.sum()) * tile,
            "fraction_of_weights_skipped": float(skipped.sum()) * tile / (ROWS * WIDTH),
            "proven_by_tile": proven.sum(dim=0).tolist(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = {name: {bits: measure(value, bits) for bits in (4, 8)} for name, value in fixtures()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
