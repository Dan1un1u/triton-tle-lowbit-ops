"""Extract a single logical Down8 weight matrix from a verified HTP layer."""

import argparse
import struct
from pathlib import Path

import numpy as np


QPARAM_RECORD = struct.Struct("<32sfi2f")


def decode_hmx_weights(path, n, k):
    packed = np.fromfile(path, dtype=np.uint8)
    if n % 32 or k % 32 or packed.size != n * k // 2:
        raise ValueError("unexpected HMX W4 payload shape")
    codes = np.empty(packed.size * 2, dtype=np.int8)
    codes[::2] = packed & 15
    codes[1::2] = packed >> 4
    codes[codes >= 8] -= 16
    return codes.reshape(n // 32, k // 32, 8, 32, 4).transpose(0, 3, 1, 2, 4).reshape(n, k)


def read_middle_qparams(path):
    for name, scale, zero_point, _, _ in QPARAM_RECORD.iter_unpack(path.read_bytes()):
        if name.rstrip(b"\0") == b"middle":
            if not np.isfinite(scale) or scale <= 0 or not 0 <= zero_point <= 255:
                raise ValueError("invalid Down8 activation qparams")
            return scale, zero_point
    raise ValueError("missing middle activation qparams")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer-dir", type=Path, required=True)
    parser.add_argument("--model-package", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--activation-u8", type=Path, help="optional row-major U8 capture")
    args = parser.parse_args()

    n, k = 3072, 8192
    layer = args.layer_dir
    weights = decode_hmx_weights(layer / "down_weight_w4_hmx.bin", n, k)
    weight_scales = np.fromfile(layer / "down_weight_w4_scale_f32.bin", dtype="<f4")
    if weight_scales.shape != (n,) or not np.all(np.isfinite(weight_scales) & (weight_scales > 0)):
        raise ValueError("invalid W4 channel scales")
    scale, zero_point = read_middle_qparams(layer / "qparams_u8.bin")

    if args.activation_u8:
        values = np.fromfile(args.activation_u8, dtype=np.uint8)
        if not values.size or values.size % k:
            raise ValueError("activation capture must contain complete K rows")
        activation = values.reshape(-1, k)
        activation_source = "htp_u8_capture"
    else:
        rng = np.random.default_rng(20261127)
        activation = rng.integers(0, 256, size=(64, k), dtype=np.uint8)
        activation_source = "seeded_synthetic_u8"

    np.savez_compressed(
        args.output, weight_i4_codes=weights, weight_scales=weight_scales,
        activation_u8=activation, activation_scale=np.float32(scale),
        activation_zero_point=np.int32(zero_point), model_package=args.model_package,
        activation_source=activation_source,
    )


if __name__ == "__main__":
    main()
