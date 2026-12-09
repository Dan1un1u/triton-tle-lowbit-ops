"""Same-card Prefill schedule tests with BF16 Q/K/V and the INT8 QK contract."""

import argparse
import json
import math
from pathlib import Path

import torch
import triton
import triton.language as tl

from lowbit_ops.backends.hygon_bw1000.production.attention_wave_steady_probe import compile_library, launch_wave, load_library, vendor_runner
from lowbit_ops.backends.hygon_bw1000.prefill_qkv import (
    MatrixKeyPages, MatrixValuePages, quantize_prefill_query, write_prefill_kv,
)
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.backends.hygon_bw1000.production.bw1000_wave_packing import pack_wave_pages
from lowbit_ops.ops.attention.cache import allocate_paged_kv
from lowbit_ops.ops.attention.prefill_layout import complete_geometry
from lowbit_ops.validation.reference import attention_reference
from lowbit_ops.quantization.tensors import quantize_rows


SCHEDULES = {
    60: "recompiled-q128",
    61: "sample-stages",
    62: "reverse-q128",
    63: "q256-8wave",
    64: "q256-4wave",
    65: "q128-8wave",
    66: "q128-2wave",
    67: "pingpong-lds",
    68: "prefetch-lds",
    69: "reverse-q64",
    70: "split8192-q128",
    71: "split8192-q256",
    72: "split4096-q128",
    73: "split16384-q128",
}
SPLITS = {70: 8192, 71: 8192, 72: 4096, 73: 16384}
FRAGMENT_PAIRS = {118: (True, False), 119: (False, True), 120: (True, True),
                  122: (True, True), 123: (False, True), 125: (False, True)}
TOKEN_MAJOR_QUERY = frozenset((124, 125))


@triton.jit
def merge_prefill_parts(Partial, Statistics, Output, ROWS: tl.constexpr,
                        PARTS: tl.constexpr, PART_TILE: tl.constexpr, ROW_TILE: tl.constexpr):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    part = tl.arange(0, PART_TILE)
    col = tl.arange(0, 128)
    stat = (part[:, None] * ROWS + row[None, :]) * 2
    valid = part[:, None] < PARTS
    maxima = tl.load(Statistics + stat, valid, other=-float("inf"))
    masses = tl.load(Statistics + stat + 1, valid, other=0)
    peak = tl.max(maxima, axis=0)
    peak = tl.where(peak > -float("inf"), peak, 0.0)
    weight = tl.exp2(maxima - peak[None, :])
    denom = tl.sum(masses * weight, axis=0)
    result = tl.full((ROW_TILE, 128), 0.0, tl.float32)
    for p in tl.static_range(PARTS):
        shift = tl.sum(tl.where(part[:, None] == p, weight, 0.0), axis=0)
        numerator = tl.load(Partial + (p * ROWS + row[:, None]) * 128 + col[None, :])
        result += numerator * shift[:, None]
    tl.store(Output + row[:, None] * 128 + col[None, :], result / tl.maximum(denom[:, None], 1.0))


def issue(entry, operands, geometry, output, stats, tokens, keys, variant, dtype):
    status = entry.geometry(
        geometry.data_ptr(), *(operand.data_ptr() for operand in operands),
        output.data_ptr(), stats.data_ptr() if stats is not None else None,
        tokens * 8, keys, 128.0 ** -.5 * math.log2(math.e),
        torch.cuda.current_stream(output.device).cuda_stream, variant, int(dtype == torch.bfloat16),
    )
    if status:
        raise RuntimeError(f"Native BW1000 schedule launch returned HIP status {status}")


def measure(entry, control_entry, replay, keys, args, record):
    fp16_vendor = getattr(args, "fp16_vendor", False)
    compress_value = getattr(args, "compress_value", False)
    use_center_control = getattr(args, "fragment_pairs", False) or getattr(args, "token_query", False)
    use_softmax_control = (compress_value or getattr(args, "key_order", False)
                           or getattr(args, "center_cache", False) or use_center_control)
    dtype = torch.float16 if fp16_vendor else torch.bfloat16
    q, k, v = (x.to(DEVICE, dtype=dtype) for x in replay)
    k, v = k[:keys], v[:keys]
    tokens = q.shape[0]
    pages = keys // 64
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device=DEVICE)[None, :]
    slots = (table.T * 64 + torch.arange(64, device=DEVICE)[None, :]).reshape(-1).long()
    length = torch.tensor([keys], dtype=torch.int32, device=DEVICE)
    q_start = torch.tensor([0, tokens], dtype=torch.int32, device=DEVICE)
    geometry = complete_geometry(table, length, q_start, keys, tokens, 64, pages)
    key, val = allocate_paged_kv(pages, 64, 4, 128, 128, bits=8, device=DEVICE)
    key = MatrixKeyPages(key.codes, key.scales, 128, 8, page_strided=True)
    val = MatrixValuePages(val.codes, val.scales, 128, 8, page_strided=True)
    last = slice(keys - tokens, keys)
    write_prefill_kv(k, v, slots, key, val, row_tile=32, value_mmac_layout=True)

    def prepare(append, compressed=False, pair_key=False, pair_value=False, token_major_query=False):
        if append:
            write_prefill_kv(k[last], v[last], slots[last], key, val, row_tile=32, value_mmac_layout=True)
        coded = quantize_prefill_query(q, row_tile=32)
        return pack_wave_pages(
            coded, key, val, table, length, keys, permuted_keys=True, transpose_scales=False,
            value_mmac_layout=True, compressed_values=compressed, paired_key=pair_key, paired_value=pair_value,
            token_major_query=token_major_query,
        )

    ready = prepare(False)
    candidate_ready = prepare(False, True) if compress_value else ready
    old, new = torch.empty_like(q), torch.empty_like(q)
    vendor = None
    if fp16_vendor:
        vendor, _ = vendor_runner(q, k, v, slots, table, length, q_start)

    def run_control(operands, page_geometry):
        if use_softmax_control:
            issue(control_entry, operands, page_geometry, old, None, tokens, keys,
                  111 if use_center_control else 91, q.dtype)
            return old
        return launch_wave(control_entry, *operands, old, tokens, keys, 47, geometry=page_geometry)

    def control(append):
        return run_control(prepare(True) if append else ready, geometry)

    reference = control(False).clone()
    oracles = {}
    rows = tokens * 32
    for variant in args.variants or tuple(SCHEDULES):
        name = SCHEDULES[variant]
        pair_key, pair_value = FRAGMENT_PAIRS.get(variant, (False, False))
        token_major_query = variant in TOKEN_MAJOR_QUERY
        variant_ready = (prepare(False, compress_value, pair_key, pair_value, token_major_query)
                         if pair_key or pair_value or token_major_query else candidate_ready)
        split = SPLITS.get(variant)
        parts = triton.cdiv(keys, split) if split else 1
        partial = torch.empty((parts, rows, 128), device=DEVICE, dtype=torch.float32) if split else new
        cycles = None
        peaks = None
        stats = torch.empty((parts, rows, 2), device=DEVICE, dtype=torch.float32) if split else None
        if variant == 61:
            cycles = torch.zeros((tokens * 8 // 128 // 64, keys // 1024, 4), device=DEVICE, dtype=torch.int64)
            stats = cycles
        if getattr(args, "key_order", False) and variant in (106, 107):
            peaks = torch.empty((rows // 128, 2), device=DEVICE, dtype=torch.int32)
            stats = peaks

        def candidate(append):
            operands = prepare(True, compress_value, pair_key, pair_value, token_major_query) if append else variant_ready
            issue(entry, operands, geometry, partial, stats, tokens, keys, variant, q.dtype)
            if split:
                merge_prefill_parts[(rows // 8,)](
                    partial, stats, new, rows, parts, triton.next_power_of_2(parts), 8,
                    num_warps=4, enable_fp_fusion=False,
                )
            return new

        try:
            arms = {"control": lambda: control(False), "candidate": lambda: candidate(False),
                    "control_full": lambda: control(True), "full": lambda: candidate(True)}
            if vendor is not None:
                arms["vendor_fp16"] = vendor
            data, _ = paired(arms, burst=2, rounds=5)
            if vendor is not None:
                data["speedup_fp16"] = data["median_us"]["vendor_fp16"] / data["median_us"]["full"]
            value = candidate(True).clone()
            if not torch.equal(value, candidate(False)):
                raise RuntimeError("Attention differs between prepared and full replay")
            data["to_current_l2"] = validate(name, value, reference)
            data["full_matches_ready"] = True
            data["elements"] = value.numel()
            if cycles is not None:
                sample = cycles.cpu().reshape(-1, 4)
                sample = sample[(sample > 0).all(dim=1)]
                if not sample.numel():
                    raise RuntimeError("Cycle instrumentation did not produce positive sample records")
                data["stage_cycles"] = dict(zip(("load", "qk_and_scale", "online_softmax", "pv_and_barrier"),
                                                 sample.median(dim=0).values.tolist(), strict=True))
                data["cycle_samples"] = sample.shape[0]
            if peaks is not None:
                visits, changes = peaks.sum(dim=0, dtype=torch.int64).tolist()
                if not 0 < changes <= visits:
                    raise RuntimeError("Invalid Softmax peak update counters")
                data["sampled_peak_visits"] = visits
                data["sampled_peak_changes"] = changes
            if args.oracle:
                if split not in oracles:
                    oracles[split] = attention_reference(
                        *(quantize_rows(x.transpose(0, 1).unsqueeze(0).contiguous()) for x in (q,k,v)),
                        causal=True, query_start=keys - tokens, block_keys=32, keys_per_split=split,
                        fp16_pv_operands=True, pv_int8=False, dequantize_value=True,
                        output_dtype=q.dtype, row_chunk=64,
                    ).squeeze(0).transpose(0, 1)
                data["pytorch_l2"] = validate(name + " PyTorch", value, oracles[split])
            if getattr(args, "missing_page", False):
                if split or cycles is not None:
                    raise ValueError("Missing-page check requires the fused Attention output")
                missing = table.clone()
                missing[0, 0] = -1
                check = complete_geometry(missing, length, q_start, keys, tokens, 64, pages)
                coded = quantize_prefill_query(q, row_tile=32)
                operands = pack_wave_pages(
                    coded, key, val, missing, length, keys,
                    permuted_keys=True, transpose_scales=False, value_mmac_layout=True,
                )
                run_control(operands, check)
                if compress_value or pair_key or pair_value or token_major_query:
                    operands = pack_wave_pages(
                        coded, key, val, missing, length, keys, permuted_keys=True,
                        transpose_scales=False, value_mmac_layout=True, compressed_values=compress_value,
                        paired_key=pair_key, paired_value=pair_value, token_major_query=token_major_query,
                    )
                issue(entry, operands, check, new, peaks, tokens, keys, variant, q.dtype)
                data["missing_page_l2"] = validate(name + " missing-page fallback", new, old)
        except (RuntimeError, ValueError, triton.CompilationError) as exc:
            data = {"error": str(exc)}
        record[name] = data
        print("PREFILL_SCHEDULE", keys, name,
              json.dumps({k:v for k,v in data.items() if k != "samples_us"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keys", type=int, nargs="+", default=(32768, 8192))
    parser.add_argument("--variants", type=int, nargs="+", choices=sorted(SCHEDULES))
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1 and triton.runtime.driver.active.get_current_target().arch == "gfx936"
    path = Path("/work/libbw1000-attention-wave-schedule.so")
    library, entry = (compile_library(Path("/work/attention_wave_schedule.hip")) if args.build else load_library(path))
    control, control_entry = load_library(Path("/work/libbw1000-attention-wave-steady.so"))
    data = torch.load(args.replay, map_location="cpu", weights_only=True)["qkv"]
    results = {}
    for keys in args.keys:
        results[str(keys)] = {}
        measure(entry, control_entry, data, keys, args, results[str(keys)])
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
