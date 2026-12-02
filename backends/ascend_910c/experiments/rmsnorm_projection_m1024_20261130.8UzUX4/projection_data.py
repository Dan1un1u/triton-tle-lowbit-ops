"""CPU references for full-width Llama RMSNorm projections."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from irq_rsqrt import encode_epsilon, reciprocal_rms_q16_reference


WIDTH = 3072
WEIGHT_SHAPE = (WIDTH, WIDTH)
SITE_OUTPUT_WIDTHS = {"input": WIDTH, "post_attention": 8192}
MULTIPLIER_FRACTIONAL_BITS = 24
SITE_WEIGHT_KEYS = {
    "input": "model.layers.0.self_attn.q_proj.weight",
    "post_attention": "model.layers.0.mlp.gate_proj.weight",
}
FIXTURE_NAMES = {
    (site, rows): f"layer0_{site}_rmsnorm_{phase}_m{rows}_cpu.npz"
    for site in ("input", "post_attention")
    for phase, rows in (("decode", 1), ("prefill", 64))
}


@dataclass(frozen=True)
class Fixture:
    path: Path
    site: str
    residual: np.ndarray
    gamma: np.ndarray
    shadow: np.ndarray
    square_sum: np.ndarray
    input_scale: np.float32
    input_zero: int
    eps: np.float32


@dataclass(frozen=True)
class ProjectionCase:
    fixture: Fixture
    weight_fp32: np.ndarray
    weight_i8: np.ndarray
    weight_scale: np.ndarray
    weight_sum: np.ndarray
    correction: np.ndarray
    output_scale: np.float32
    output_zero: int
    signed_input: np.ndarray
    raw_dot: np.ndarray
    centered_dot: np.ndarray
    row_coefficient: np.ndarray
    float_reference: np.ndarray
    integer_projection: np.ndarray
    expected_u8: np.ndarray
    float_expected_u8: np.ndarray
    eps_term_q8: int
    reciprocal_q16: np.ndarray
    output_multiplier_q24: np.ndarray
    fixed_expected_u8: np.ndarray
    fixedpoint_abs_product_bound: int
    weight_bits: int = 8
    weight_packed: np.ndarray | None = None


def _load_fixture(path, site, rows):
    with np.load(path, allow_pickle=False) as data:
        if data["rms_site"].item() != site:
            raise ValueError(f"{path}: expected {site} RMSNorm")
        residual = np.ascontiguousarray(data["rms_residual"], dtype=np.float32)
        gamma = np.ascontiguousarray(data["rms_gamma"], dtype=np.float16)
        shadow = np.ascontiguousarray(data["rms_shadow"], dtype=np.uint8)
        square_sum = np.ascontiguousarray(data["rms_square_sum"], dtype=np.int32)
        input_scale = np.float32(data["rms_input_scale"].item())
        input_zero = int(data["rms_input_zero"].item())
        eps = np.float32(data["rms_epsilon"].item())
    if residual.shape != (rows, WIDTH) or shadow.shape != residual.shape:
        raise ValueError(f"{path}: expected residual and shadow shape {(rows, WIDTH)}")
    if gamma.shape != (WIDTH,) or square_sum.shape != (rows,):
        raise ValueError(f"{path}: expected gamma shape {(WIDTH,)} and sums shape {(rows,)}")
    if not np.isfinite(input_scale) or input_scale <= 0 or not 0 <= input_zero <= 255:
        raise ValueError(f"{path}: invalid input U8 grid")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError(f"{path}: invalid epsilon")
    if not np.isfinite(residual).all() or not np.isfinite(gamma).all():
        raise ValueError(f"{path}: residual and gamma must be finite")
    centered = shadow.astype(np.int32) - input_zero
    if not np.array_equal(quantize_shadow(residual, input_scale, input_zero), shadow):
        raise ValueError(f"{path}: input shadow differs from the U8 specification")
    if not np.array_equal(np.sum(centered * centered, axis=1, dtype=np.int32), square_sum):
        raise ValueError(f"{path}: integer square sum differs from the U8 specification")
    return Fixture(path, site, residual, gamma, shadow, square_sum, input_scale, input_zero, eps)


def load_fixtures(paths):
    """Load the four recalibrated CPU sample files from individual paths or directories."""
    expected = set(FIXTURE_NAMES.values())
    candidates = {}
    for value in paths:
        path = Path(value)
        if not path.exists():
            raise FileNotFoundError(path)
        matches = path.rglob("layer0_*_rmsnorm_*_cpu.npz") if path.is_dir() else (path,)
        for candidate in matches:
            if candidate.name not in expected or not candidate.is_file():
                continue
            candidate = candidate.resolve()
            previous = candidates.setdefault(candidate.name, candidate)
            if previous != candidate and previous.read_bytes() != candidate.read_bytes():
                raise ValueError(f"Conflicting copies of {candidate.name}: {previous} and {candidate}")
    missing = expected - candidates.keys()
    if missing:
        raise FileNotFoundError("Missing CPU fixtures: " + ", ".join(sorted(missing)))
    return {
        (site, rows): _load_fixture(candidates[name], site, rows)
        for (site, rows), name in FIXTURE_NAMES.items()
    }


def _decode_bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def _load_safetensors_weight(path, weight_key, shape):
    if not weight_key:
        raise ValueError("A weight_key is required for a full safetensors shard")
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        if header_size > min(64 * 1024 * 1024, path.stat().st_size - 8):
            raise ValueError(f"{path}: invalid safetensors header")
        header = json.loads(stream.read(header_size))
        entry = header[weight_key]
        if tuple(entry["shape"]) != shape:
            raise ValueError(f"{weight_key}: expected {shape}, got {entry['shape']}")
        dtype = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[entry["dtype"]]
        start, end = entry["data_offsets"]
        byte_count = end - start
        if start < 0 or byte_count != shape[0] * shape[1] * np.dtype(dtype).itemsize:
            raise ValueError(f"{weight_key}: invalid safetensors data range")
        stream.seek(8 + header_size + start)
        weight = np.frombuffer(stream.read(byte_count), dtype=dtype).reshape(shape)
    return _decode_bf16(weight) if entry["dtype"] == "BF16" else weight


def load_projection_weight(path, *, weight_key=None, raw_dtype="float32", output_width=WIDTH):
    """Read one full float weight matrix in PyTorch [out, in] order."""
    path = Path(path)
    shape = (output_width, WIDTH)
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        weight = _load_safetensors_weight(path, weight_key, shape)
    elif suffix == ".npy":
        weight = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if weight_key is None and len(data.files) != 1:
                raise ValueError("Select weight_key for an NPZ containing several arrays")
            weight = data[weight_key if weight_key is not None else data.files[0]]
    elif suffix == ".bin":
        dtype = {"float32": "<f4", "float16": "<f2", "bfloat16": "<u2"}[raw_dtype]
        weight = np.fromfile(path, dtype=dtype).reshape(shape)
        if raw_dtype == "bfloat16":
            weight = _decode_bf16(weight)
    else:
        raise ValueError(f"{path}: expected .safetensors, .npy, .npz or .bin")
    if weight.shape != shape or not np.issubdtype(weight.dtype, np.floating):
        raise ValueError(f"{path}: expected a floating-point matrix of shape {shape}")
    weight = np.ascontiguousarray(weight, dtype=np.float32)
    if not np.isfinite(weight).all():
        raise ValueError(f"{path}: projection weights must be finite")
    return weight


def add_projection_weight_arguments(parser, *, required=True):
    """Add weight paths and optionally file format parameters to a runner."""
    for prefix in ("input", "post"):
        parser.add_argument(f"--{prefix}-weight", required=required, type=Path)
        parser.add_argument(
            f"--{prefix}-weight-key",
            help="Override layer-0 Q/Gate key for safetensors or select a multi-array NPZ key",
        )
        parser.add_argument(
            f"--{prefix}-weight-dtype", choices=("float32", "float16", "bfloat16"),
            default="float32", help="Storage dtype of a raw .bin weight",
        )


def load_site_weights(args):
    """Read full layer-0 Q and Gate matrices from the runner's parsed paths."""
    weights = {}
    for site, prefix in (("input", "input"), ("post_attention", "post")):
        path = getattr(args, f"{prefix}_weight")
        weight_key = getattr(args, f"{prefix}_weight_key")
        if weight_key is None and Path(path).suffix.lower() == ".safetensors":
            weight_key = SITE_WEIGHT_KEYS[site]
        weights[site] = load_projection_weight(
            path,
            weight_key=weight_key,
            raw_dtype=getattr(args, f"{prefix}_weight_dtype"),
            output_width=SITE_OUTPUT_WIDTHS[site],
        )
    return weights


def quantize_shadow(residual, input_scale, input_zero):
    affine = residual * (np.float32(1) / input_scale) + np.float32(input_zero)
    return _round_u8(affine)


def _round_u8(affine):
    return np.trunc(np.clip(affine, 0, 255) + np.float32(0.5)).astype(np.uint8)


def quantize_projection(projected, output_scale, output_zero):
    return _round_u8(projected / output_scale + np.float32(output_zero))


def encode_output_multiplier(weight_scale, output_scale, *, fractional_bits):
    """Encode the positive per-channel ratio weight_scale / output_scale."""
    if not 0 <= fractional_bits <= 30:
        raise ValueError("Output multiplier fractional_bits must be between 0 and 30")
    ratio = np.asarray(weight_scale, dtype=np.float64) / float(output_scale)
    multiplier = np.floor(ratio * (1 << fractional_bits) + 0.5)
    if (
        not np.isfinite(multiplier).all()
        or np.any(multiplier < 0)
        or np.any(multiplier > np.iinfo(np.int32).max)
    ):
        raise ValueError("Output multiplier exceeds its nonnegative int32 range")
    return multiplier.astype(np.int32)


def fixedpoint_product_bound(centered_dot, reciprocal_q16, multiplier_q, *, multiplier_fractional_bits):
    """Prove signed int64 safety for both multiply stages and rounding bias."""
    if not 0 <= multiplier_fractional_bits <= 30:
        raise ValueError("Output multiplier fractional_bits must be between 0 and 30")
    bias = 1 << (16 + multiplier_fractional_bits - 1)
    largest_dot = int(np.max(np.abs(np.asarray(centered_dot, dtype=np.int64))))
    largest_reciprocal = int(np.max(np.abs(np.asarray(reciprocal_q16, dtype=np.int64))))
    largest_multiplier = int(np.max(np.abs(np.asarray(multiplier_q, dtype=np.int64))))
    dot_q16_bound = largest_dot * largest_reciprocal
    product_bound = dot_q16_bound * largest_multiplier
    int64_max = int(np.iinfo(np.int64).max)
    if dot_q16_bound > int64_max or product_bound > int64_max - bias:
        raise OverflowError("Fixed-point projection exceeds the signed int64 product range")
    return product_bound


def fixedpoint_projection_u8(
    centered_dot, reciprocal_q16, multiplier_q, output_zero, *, multiplier_fractional_bits
):
    """Requantize centered MAC with one final half-up arithmetic shift."""
    dot = np.asarray(centered_dot, dtype=np.int64)
    reciprocal = np.asarray(reciprocal_q16, dtype=np.int64).reshape(-1, 1)
    multiplier = np.asarray(multiplier_q, dtype=np.int64).reshape(1, -1)
    if dot.shape != (reciprocal.size, multiplier.size):
        raise ValueError("Expected one reciprocal per row and one multiplier per output channel")
    fixedpoint_product_bound(
        dot, reciprocal, multiplier, multiplier_fractional_bits=multiplier_fractional_bits
    )
    shift = 16 + multiplier_fractional_bits
    bias = 1 << (shift - 1)
    requantized = ((dot * reciprocal * multiplier + bias) >> shift) + output_zero
    return np.clip(requantized, 0, 255).astype(np.uint8)


def fold_and_quantize_weights(weight_fp32, gamma, *, weight_bits=8):
    """Fold gamma across the input dimension, then quantize each output channel."""
    if weight_bits not in (4, 8):
        raise ValueError("weight_bits must be 4 or 8")
    limit = (1 << (weight_bits - 1)) - 1
    folded = weight_fp32 * gamma.astype(np.float32)[None, :]
    max_abs = np.max(np.abs(folded), axis=1)
    scale = max_abs / np.float32(limit)
    divisor = np.where(scale > 0, scale, np.float32(1))
    signed = np.clip(np.rint(folded / divisor[:, None]), -limit, limit).astype(np.int8)
    weight_sum = np.sum(signed, axis=1, dtype=np.int32)
    return signed, scale, weight_sum


def pack_w4_channel_pairs(weight_i8):
    """Pack signed W[N,K] into bytes P[K,N/2], low nibble first."""
    low = weight_i8[0::2, :].astype(np.uint8) & np.uint8(15)
    high = weight_i8[1::2, :].astype(np.uint8) & np.uint8(15)
    return np.ascontiguousarray((low | (high << np.uint8(4))).T)


def calibrate_output_grid(projected):
    """Use one asymmetric U8 min-max grid for both shapes at a given RMSNorm site."""
    minimum = min(0.0, *(float(np.min(output)) for output in projected))
    maximum = max(0.0, *(float(np.max(output)) for output in projected))
    if minimum == maximum:
        return np.float32(1), 0
    scale = np.float32((maximum - minimum) / 255)
    zero = int(np.clip(np.floor(-minimum / float(scale) + 0.5), 0, 255))
    return scale, zero


def _floating_projection(fixture, weight):
    x = fixture.residual
    mean_square = np.mean(x * x, axis=1, keepdims=True, dtype=np.float32)
    inverse = np.float32(1) / np.sqrt(mean_square + fixture.eps)
    normalized = (x * inverse) * fixture.gamma.astype(np.float32)
    return normalized @ weight.T


def prepare_projection(fixtures, weight, *, weight_bits=8):
    """Prepare input, weights, centered integer MACs, and floating and U8 goldens."""
    if isinstance(weight, Mapping):
        site_shapes = SITE_OUTPUT_WIDTHS
        weights = weight
    else:
        site_shapes = dict.fromkeys(SITE_OUTPUT_WIDTHS, WIDTH)
        weights = dict.fromkeys(SITE_OUTPUT_WIDTHS, weight)
    result = {}
    for site, output_width in site_shapes.items():
        site_weight = np.ascontiguousarray(weights[site], dtype=np.float32)
        shape = (output_width, WIDTH)
        if site_weight.shape != shape or not np.isfinite(site_weight).all():
            raise ValueError(f"{site}: expected a finite weight matrix of shape {shape}")
        keys = ((site, 1), (site, 64))
        m1, m64 = (fixtures[key] for key in keys)
        if not np.array_equal(m1.gamma, m64.gamma):
            raise ValueError(f"{site}: M1 and M64 gamma differ")
        weight_i8, weight_scale, weight_sum = fold_and_quantize_weights(
            site_weight, m1.gamma, weight_bits=weight_bits
        )
        weight_packed = pack_w4_channel_pairs(weight_i8) if weight_bits == 4 else None
        # W4 uses an independent CPU integer matmul on dense, unpacked codes.
        # Keep the existing exact FP64 GEMM for W8. Its sum is bounded by
        # WIDTH * 128 * 127, below both the INT32 and FP64 exact limits.
        dot_dtype = np.int32 if weight_bits == 4 else np.float64
        dot_weights = weight_i8.astype(dot_dtype)
        float_references = [_floating_projection(fixtures[key], site_weight) for key in keys]
        output_scale, output_zero = calibrate_output_grid(float_references)
        multiplier_q24 = encode_output_multiplier(
            weight_scale, output_scale, fractional_bits=MULTIPLIER_FRACTIONAL_BITS
        )
        for key, float_reference in zip(keys, float_references):
            fixture = fixtures[key]
            signed_input = (fixture.shadow.astype(np.int16) - 128).astype(np.int8)
            raw_dot = (signed_input.astype(dot_dtype) @ dot_weights.T).astype(np.int32, copy=False)
            correction = (128 - fixture.input_zero) * weight_sum
            centered_dot = raw_dot + correction[None, :]

            sx = fixture.input_scale
            real_sum = (fixture.square_sum.astype(np.float32) * sx) * sx
            inverse = np.float32(1) / np.sqrt(real_sum / np.float32(WIDTH) + fixture.eps)
            row_coefficient = sx * inverse
            integer_projection = (
                centered_dot.astype(np.float32) * weight_scale[None, :]
            ) * row_coefficient[:, None]
            eps_term_q8 = encode_epsilon(fixture.eps, sx)
            reciprocal_q16 = reciprocal_rms_q16_reference(fixture.square_sum, eps_term_q8)
            product_bound = fixedpoint_product_bound(
                centered_dot, reciprocal_q16, multiplier_q24,
                multiplier_fractional_bits=MULTIPLIER_FRACTIONAL_BITS,
            )
            fixed_output = fixedpoint_projection_u8(
                centered_dot, reciprocal_q16, multiplier_q24, output_zero,
                multiplier_fractional_bits=MULTIPLIER_FRACTIONAL_BITS,
            )
            result[key] = ProjectionCase(
                fixture=fixture,
                weight_fp32=site_weight,
                weight_i8=weight_i8,
                weight_scale=weight_scale,
                weight_sum=weight_sum,
                correction=correction,
                output_scale=output_scale,
                output_zero=output_zero,
                signed_input=signed_input,
                raw_dot=raw_dot,
                centered_dot=centered_dot,
                row_coefficient=row_coefficient,
                float_reference=float_reference,
                integer_projection=integer_projection,
                expected_u8=quantize_projection(integer_projection, output_scale, output_zero),
                float_expected_u8=quantize_projection(float_reference, output_scale, output_zero),
                eps_term_q8=eps_term_q8,
                reciprocal_q16=reciprocal_q16,
                output_multiplier_q24=multiplier_q24,
                fixed_expected_u8=fixed_output,
                fixedpoint_abs_product_bound=product_bound,
                weight_bits=weight_bits,
                weight_packed=weight_packed,
            )
    return result


def compare_projection(output_u8, case, *, expected_u8=None, centered_dot=None):
    """Summarize U8 agreement and error against the unquantized FP32 projection."""
    output_u8 = np.asarray(output_u8)
    if output_u8.dtype != np.uint8 or output_u8.shape != case.expected_u8.shape:
        raise ValueError("Projection output must be U8 with the fixture's shape")
    expected = case.expected_u8 if expected_u8 is None else expected_u8
    delta = np.abs(output_u8.astype(np.int16) - expected.astype(np.int16))
    dequantized = (output_u8.astype(np.float32) - case.output_zero) * case.output_scale
    error = np.abs(dequantized - case.float_reference)
    metrics = {
        "u8_mismatches": int(np.count_nonzero(delta)),
        "max_u8_delta": int(np.max(delta)),
        "dequant_mae_vs_fp32": float(np.mean(error, dtype=np.float64)),
        "dequant_max_abs_vs_fp32": float(np.max(error)),
    }
    if centered_dot is not None:
        metrics["centered_dot_mismatches"] = int(np.count_nonzero(centered_dot != case.centered_dot))
    return metrics


def compare_fixedpoint_to_exact_inverse(case):
    """Separate the effect of the fixed-point epilogue from quantization error."""
    delta = np.abs(case.fixed_expected_u8.astype(np.int16) - case.expected_u8.astype(np.int16))
    difference = delta.astype(np.float32) * case.output_scale
    return {
        "u8_mismatches": int(np.count_nonzero(delta)),
        "max_u8_delta": int(np.max(delta)),
        "dequant_mae_vs_exact_inverse": float(np.mean(difference, dtype=np.float64)),
        "dequant_max_abs_vs_exact_inverse": float(np.max(difference)),
    }
