"""Check packed wave fragments on the real BW1000 Prefill boundary."""

import argparse
import ctypes
import json
import math
from pathlib import Path
import subprocess

import torch
import triton

from lowbit_ops.ops.attention import low_bit_paged_attention
from lowbit_ops.backends.hygon_bw1000.prefill_qkv import quantize_prefill_query, write_prefill_kv
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.attention.cache import allocate_paged_kv, quantize_token_heads, write_paged_kv
from lowbit_ops.ops.attention.prefill_layout import complete_geometry, stage_prefill_pages
from lowbit_ops.validation.reference import attention_reference
from lowbit_ops.quantization.tensors import quantize_rows
from lowbit_ops.backends.hygon_bw1000.production.verify_attention_lds import ATTENTION, LdsKernel


CONFIGS = {
    "shared-4w-q128-k64": 0,
    "direct-4w-q128-k64": 1,
    "shared-4w-q64-k64": 2,
    "shared-2w-q64-k64": 3,
    "shared-4w-q128-k32": 4,
    "direct-4w-q128-k32": 5,
    "v-lds-4w-q128-k64": 6,
    "k-lds-4w-q128-k64": 7,
    "v-lds-skip-rescale-4w-q128-k64": 8,
    "shared-skip-rescale-4w-q128-k64": 9,
    "v-lds-8w-q128-k64": 10,
    "v-lds-skip-rescale-8w-q128-k64": 11,
    "shared-skip-rescale-4w-q128-k32": 12,
    "v-lds-skip-rescale-4w-q128-k32": 13,
    "direct-skip-rescale-4w-q128-k64": 14,
    "v-lds-8w-q128-k32": 15,
    "v-lds-skip-rescale-8w-q128-k32": 16,
    "direct-skip-rescale-4w-q128-k32": 17,
    "shared-skip-rescale-8w-q256-k32": 18,
    "shared-skip-rescale-8w-q256-k64": 19,
    "shared-skip-rescale-4w-q128-k16": 20,
    "v-lds-skip-rescale-8w-q256-k32": 21,
    "shared-vote-early-4w-q128-k32": 22,
    "shared-packed-scales-4w-q128-k32": 23,
    "shared-packed-scales-vote-early-4w-q128-k32": 24,
    "shared-factor-q-scale-4w-q128-k32": 25,
    "shared-packed-k-factor-q-scale-4w-q128-k32": 26,
    "shared-packed-fp32-4w-q128-k32": 27,
    "shared-packed-fp32-factor-q-scale-4w-q128-k32": 28,
    "canonical-p-4w-q128-k32": 29,
    "canonical-p-4w-q128-k64": 30,
    "canonical-p-v-lds-4w-q128-k32": 31,
    "canonical-p-direct-4w-q128-k32": 32,
    "canonical-p-packed-fp32-4w-q128-k32": 33,
    "canonical-p-double-lds-4w-q128-k32": 34,
    "canonical-p-prefetch-kv-4w-q128-k32": 35,
    "canonical-p-prefetch-v-4w-q128-k32": 36,
    "shared-packed-k-factor-prefetch-kv-4w-q128-k32": 37,
    "canonical-p-split-mask-packed-fp32-4w-q128-k32": 38,
    "canonical-p-split-mask-4w-q128-k32": 39,
    "canonical-p-split-mask-packed-fp32-4w-q128-k64": 40,
    "canonical-p-resident-prefix-packed-fp32-4w-q128-k32": 41,
    "canonical-p-resident-prefix-4w-q128-k32": 42,
    "resident-prefix-lane-mass-4w-q128-k32": 43,
    "resident-prefix-lane-mass-early-max-4w-q128-k32": 44,
    "steady-prefix-lds-kv-q128-k32": 47,
    "steady-prefix-lds-v-q128-k32": 48,
    "steady-prefix-direct-q128-k32": 49,
    "steady-prefix-lds-kv-q128-k64": 50,
}
PACKED_K_SCALES = frozenset((23, 24, 26, 37))
PERMUTED_K_KEYS = frozenset((*range(29, 37), *range(38, 45), *range(47, 51)))
GEOMETRY_VARIANTS = frozenset((*range(41, 45), *range(47, 51)))
MASKED_FALLBACK = {41: 38, 42: 39, 43: 45, 44: 46, 47: 38, 48: 38, 49: 38, 50: 40}


def compile_library(path):
    compiler = "/opt/dtk/bin/hipcc"
    name = path.stem.replace("_", "-")
    lib_path = path.with_name(f"libbw1000-{name}.so")
    build_out = path.with_name(f"{name}-build.log")
    command = [compiler, "--offload-arch=gfx936", "-std=c++17", "-O3", "-ffp-contract=off",
               "-shared", "-fPIC", "-Rpass-analysis=kernel-resource-usage", str(path), "-o", str(lib_path)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=225)
    build_out.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(build_out.read_text()[-6000:])
    return load_library(lib_path)


def load_library(lib_path):
    owner = ctypes.CDLL(str(lib_path))
    entry = owner.bw1000_attention_wave
    entry.restype = ctypes.c_int
    entry.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                           ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    if hasattr(owner, "bw1000_attention_wave_geometry"):
        entry.geometry = owner.bw1000_attention_wave_geometry
        entry.geometry.argtypes = [ctypes.c_void_p] + entry.argtypes
        entry.geometry.restype = ctypes.c_int
    return owner, entry


def pack_operands(q8, key, value, *, permute_keys=False):
    tokens = q8.codes.shape[0]
    keys = key.shape[0] // 4
    query = q8.codes.reshape(tokens, 4, 8, 128).permute(1, 0, 2, 3).contiguous()
    qs = q8.scales.reshape(tokens, 4, 8).transpose(0, 1).contiguous()
    # QK's B fragment owns eight contiguous depth elements per lane.
    if permute_keys:
        # Arrange the key axis so C[g + 4*j] produces logical key 4*g + j.
        pk = key.reshape(4, keys // 16, 4, 4, 4, 4, 8).permute(0, 1, 4, 5, 3, 2, 6).contiguous()
        pk = pk.view(4, keys // 16, 4, 4, 16, 8)
    else:
        pk = key.reshape(4, keys // 16, 16, 4, 4, 8).permute(0, 1, 3, 4, 2, 5).contiguous()
    # PV's B fragment owns four consecutive key positions per lane.
    vp = value.reshape(4, 8, 16, keys // 16, 4, 4).permute(0, 3, 1, 4, 2, 5).contiguous()
    return query, qs, pk, vp


def launch_wave(entry, query, qs, key, ks, value, out, tokens, keys, variant, trace=None, geometry=None):
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
    assert out.is_contiguous() and out.dtype in (torch.float16, torch.bfloat16)
    stream = torch.cuda.current_stream(out.device).cuda_stream
    pointers = (query.data_ptr(), qs.data_ptr(), key.data_ptr(), ks.data_ptr(), value.data_ptr(),
                out.data_ptr(), trace.data_ptr() if trace is not None else None)
    options = (tokens * 8, keys, 128.0 ** -.5 * math.log2(math.e), stream,
               variant, int(out.dtype == torch.bfloat16))
    if variant in GEOMETRY_VARIANTS:
        assert geometry is not None and geometry.dtype == torch.int32 and geometry.is_contiguous()
        status = entry.geometry(*pointers, geometry.data_ptr(), *options)
    else:
        status = entry(*pointers, *options)
    if status:
        raise RuntimeError(f"BW1000 native wave dispatch returned HIP status {status}")
    return out


def vendor_runner(q, k, v, slots, table, length, q_start, *, active_keys=None):
    from vllm_hcu.v1.attention.backends.fa_utils import get_flash_attn_version, vllm_flash_attn_varlen_func

    queries, keys, heads, page, width = q.shape[0], k.shape[0], k.shape[1], 64, q.shape[-1]
    key_pages = torch.empty((keys // page, heads, page, width), dtype=q.dtype, device=DEVICE)
    value_pages = torch.empty((keys // page, heads, width, page), dtype=q.dtype, device=DEVICE)
    out = torch.empty_like(q)
    ones = torch.ones(1, dtype=torch.float32, device=DEVICE)
    version = get_flash_attn_version(head_size=width)
    used_keys = keys if active_keys is None else active_keys
    history = used_keys - queries

    def write(k_rows, v_rows, used_slots):
        if k_rows.numel():
            torch.ops.hcu_ops.reshape_and_cache(
                k_rows, v_rows, key_pages, value_pages, used_slots, "auto", ones, ones,
            )

    write(k, v, slots)

    def vendor(write_step):
        if write_step:
            write(k[history:used_keys], v[history:used_keys], slots[history:used_keys])
        vllm_flash_attn_varlen_func(
            q=q, k=key_pages, v=value_pages, out=out, cu_seqlens_q=q_start, max_seqlen_q=queries,
            seqused_k=length, max_seqlen_k=keys, softmax_scale=width ** -0.5, causal=True, alibi_slopes=None,
            window_size=[-1, -1], block_table=table, softcap=0.0, scheduler_metadata=None,
            fa_version=version, q_descale=None, k_descale=ones, v_descale=ones, s_aux=None,
            is_prefix_cache=True,
        )
        return out

    return lambda: vendor(True), lambda: vendor(False)


def benchmark(args, entry, owner, limit, out_path, selected=None):
    q, k, v = (x.to(DEVICE, dtype=torch.bfloat16 if args.bf16 else torch.float16)
               for x in torch.load(args.replay, map_location="cpu", weights_only=True)["qkv"])
    k, v = k[:limit], v[:limit]
    queries, heads, width = q.shape
    keys, kv_heads, _ = k.shape
    assert (queries, keys, heads, kv_heads, width) == (8192, limit, 32, 4, 128)
    page = 64
    n_pages = keys // page
    table = torch.arange(n_pages - 1, -1, -1, dtype=torch.int32, device=DEVICE)[None, :]
    slots = (table.T * page + torch.arange(page, dtype=torch.int32, device=DEVICE)).reshape(-1).long()
    length = torch.tensor([keys], dtype=torch.int32, device=DEVICE)
    q_start = torch.tensor([0, queries], dtype=torch.int32, device=DEVICE)
    key_cache, value_cache = allocate_paged_kv(n_pages, page, kv_heads, width, width, bits=8, device=DEVICE)
    history = keys - queries
    write_paged_kv(k[:history], v[:history], slots[:history], key_cache, value_cache)
    control = torch.empty_like(q)
    native = torch.empty_like(q)
    selected_out = torch.empty_like(q) if selected is not None else None
    original = ATTENTION._attention
    launcher = LdsKernel(original, "direct-p", args.out.parent / "attention-layout-ir")
    q_encode = quantize_prefill_query if args.batch_qkv else quantize_token_heads
    kv_encode = write_prefill_kv if args.batch_qkv else write_paged_kv
    vendor, vendor_ready = vendor_runner(q, k, v, slots, table, length, q_start) if args.vendor else (None, None)
    if args.fused_pack or args.selected_fused_pack:
        from lowbit_ops.backends.hygon_bw1000.production.bw1000_wave_packing import pack_wave_pages

    def update():
        if args.batch_qkv:
            kv_encode(k[history:], v[history:], slots[history:], key_cache, value_cache, row_tile=32)
            return q_encode(q, row_tile=32)
        kv_encode(k[history:], v[history:], slots[history:], key_cache, value_cache)
        return q_encode(q)

    def r7():
        q8 = update()
        ATTENTION._attention = launcher
        try:
            return low_bit_paged_attention(
                q8, key_cache, value_cache, table, length, q_start,
                max_query_len=queries, max_seq_len=keys, out=control, output_dtype=q.dtype,
                pv_int8=False, use_tuned_tile=False, prefill_layout="staged",
                num_warps=4, block_queries=128 if keys == 32768 else 64,
                block_keys=64, num_stages=1, query_head_group=8,
            )
        finally:
            ATTENTION._attention = original

    def prepare(variant=None, fused=False, q_ready=None):
        q8 = update() if q_ready is None else q_ready
        if fused:
            return pack_wave_pages(
                q8, key_cache, value_cache, table, length, keys,
                permuted_keys=variant in PERMUTED_K_KEYS, transpose_scales=variant in PACKED_K_SCALES,
                row_tile=args.pack_kv_rows, pack_queries=args.pack_q_rows,
            )
        kv, vv, ks, _ = stage_prefill_pages(key_cache, value_cache, table, length, keys, 64)
        query, qs, key, value = pack_operands(q8, kv, vv, permute_keys=variant in PERMUTED_K_KEYS)
        if variant in PACKED_K_SCALES:
            ks = ks.view(kv_heads, keys // 16, 4, 4).transpose(-1, -2).contiguous()
        return query, qs, key, ks, value

    def selected_wave():
        selected_entry, selected_variant = selected
        geometry = check_geometry(selected_variant)
        packed = prepare(selected_variant, fused=args.selected_fused_pack)
        return launch_wave(selected_entry, *packed, selected_out, queries, keys, selected_variant, geometry=geometry)

    def check_geometry(variant):
        if variant in GEOMETRY_VARIANTS:
            return complete_geometry(table, length, q_start, keys, queries, page, n_pages)
        return None

    prepared = prepare()
    ready_q = update() if args.ready_boundary else None
    print("WAVE_PACKED_INPUT", json.dumps({
        "qs_max": float(prepared[1].abs().max()), "ks_max": float(prepared[3].abs().max()),
        "value_infinite": int((~torch.isfinite(prepared[4])).sum().item()),
        "value_max": float(prepared[4].abs().max()),
    }), flush=True)
    inspector = owner.bw1000_inspect_fragments
    inspector.restype = ctypes.c_int
    inspector.argtypes = [ctypes.c_void_p] * 4
    data = torch.empty(640, dtype=torch.float32, device=DEVICE)
    status = inspector(prepared[0].data_ptr(), prepared[2].data_ptr(), data.data_ptr(),
                       torch.cuda.current_stream().cuda_stream)
    assert status == 0
    cpu = data.cpu()
    expected_p = torch.arange(256).float().view(16, 16) / 256
    q_raw = prepared[0][0].reshape(-1, 128)[:16].cpu().float()
    pk = prepared[2][0, 0].cpu().permute(2, 0, 1, 3).reshape(16, 128).float()
    expected_qk = q_raw @ pk.T
    print("WAVE_FRAGMENT_CHECK", json.dumps({
        "p_max_abs": float((cpu[:256].view(16, 16) - expected_p).abs().max()),
        "qk_max_abs": float((cpu[256:512].view(16, 16) - expected_qk).abs().max()),
        "exp2_neg_inf": cpu[512:516].tolist(), "exp2_zero_to_three": cpu[544:548].tolist(),
        "row_max": cpu[576:584].tolist(),
    }), flush=True)
    ref = r7().clone()
    results = {}
    names = args.variant or list(CONFIGS)
    configs = {name: CONFIGS[name] for name in names}
    for name, variant in configs.items():
        operands = prepare(variant) if variant in (PACKED_K_SCALES | PERMUTED_K_KEYS) else prepared
        if args.fused_pack:
            fused = prepare(variant, fused=True)
            assert all(torch.equal(x.reshape(-1), y.reshape(-1)) for x, y in zip(operands, fused, strict=True))
            operands = fused
        geometry = check_geometry(variant)

        def prepacked():
            return launch_wave(entry, *operands, native, queries, keys, variant, geometry=geometry)

        def candidate():
            return launch_wave(entry, *prepare(variant, fused=args.fused_pack), native, queries, keys, variant,
                               geometry=check_geometry(variant))

        def ready():
            return launch_wave(entry, *prepare(variant, fused=args.fused_pack, q_ready=ready_q),
                               native, queries, keys, variant, geometry=check_geometry(variant))

        try:
            probe = prepacked()
            l2 = validate(name + " prepared", probe, ref)
            arms = {"r7": r7, "prepared": prepacked, "full": candidate}
            if selected is not None:
                arms["selected"] = selected_wave
            if vendor is not None:
                arms["vendor"] = vendor
            if args.ready_boundary:
                arms["ready"] = ready
                if vendor_ready is not None:
                    arms["vendor_ready"] = vendor_ready
            timings, results_buffer = paired(arms, burst=2, rounds=5)
            final = results_buffer["full"]
            assert torch.equal(probe, final)
            result = dict(timings, l2_to_verified_r7=l2,
                          speedup=timings["median_us"]["r7"] / timings["median_us"]["full"])
            if selected is not None:
                result["speedup_to_selected"] = timings["median_us"]["selected"] / timings["median_us"]["full"]
            if args.vendor:
                result["vendor_speedup"] = timings["median_us"]["vendor"] / timings["median_us"]["full"]
            if args.ready_boundary and args.vendor:
                result["vendor_ready_speedup"] = timings["median_us"]["vendor_ready"] / timings["median_us"]["ready"]
            if args.full_reference:
                oracle = attention_reference(
                    *(quantize_rows(x.transpose(0, 1).unsqueeze(0).contiguous()) for x in (q, k, v)),
                    causal=True, query_start=history, block_keys=int(name.rsplit("-k", 1)[1]), fp16_pv_operands=True,
                    pv_int8=False, dequantize_value=True, output_dtype=q.dtype, row_chunk=64,
                ).squeeze(0).transpose(0, 1)
                result["full_l2"] = validate(name, final, oracle)
                result["elements"] = final.numel()
            if geometry is not None:
                assert int(geometry[0, 0]) == 1
                incomplete = table.clone()
                incomplete[0, 0] = -1
                invalid_geometry = complete_geometry(incomplete, length, q_start, keys, queries, page, n_pages)
                assert int(invalid_geometry[0, 0]) == 0
                q8 = update()
                ik, iv, iks, _ = stage_prefill_pages(key_cache, value_cache, incomplete, length, keys, 64)
                iq, iqs, ik, iv = pack_operands(q8, ik, iv, permute_keys=True)
                plain_variant = MASKED_FALLBACK[variant]
                expected_hole = torch.empty_like(native)
                launch_wave(entry, iq, iqs, ik, iks, iv, expected_hole, queries, keys, plain_variant)
                launch_wave(entry, iq, iqs, ik, iks, iv, native, queries, keys, variant, geometry=invalid_geometry)
                result["invalid_page_fallback_bitwise"] = torch.equal(expected_hole, native)
                assert result["invalid_page_fallback_bitwise"]
        except (RuntimeError, ValueError, triton.CompilationError) as exc:
            result = {"error": str(exc)}
            trace = torch.zeros((queries, heads, 4), dtype=torch.float32, device=DEVICE)
            launch_wave(entry, *operands, native, queries, keys, variant, trace, geometry)
            good = torch.isfinite(native)
            result["nonfinite_count"] = int((~good).sum().item())
            result["nonfinite_per_head"] = [int(x) for x in (~good).sum(dim=(0,2)).tolist()]
            sample = (~good).any(dim=-1).nonzero()[:5]
            result["bad_rows"] = [[int(t),int(h),trace[t,h].tolist(),float(native[t,h,0])]
                                  for t,h in sample.tolist()]
            result["observed_head0"] = native[0, 0, :8].float().cpu().tolist()
            result["expected_head0"] = ref[0, 0, :8].float().cpu().tolist()
        results[name] = result
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print("WAVE_ATTENTION", limit, name, json.dumps({k: v for k, v in result.items() if k != "samples_us"}),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "native/attention_wave_steady.hip")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--selected-library", type=Path)
    parser.add_argument("--selected-variant", choices=CONFIGS)
    parser.add_argument("--variant", choices=CONFIGS, action="append")
    parser.add_argument("--keys", type=int, choices=(8192, 16384, 24576, 32768), action="append")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--full-reference", action="store_true")
    parser.add_argument("--batch-qkv", action="store_true")
    parser.add_argument("--vendor", action="store_true")
    parser.add_argument("--ready-boundary", action="store_true")
    parser.add_argument("--fused-pack", action="store_true")
    parser.add_argument("--selected-fused-pack", action="store_true")
    parser.add_argument("--pack-kv-rows", type=int, choices=(16, 32, 64), default=32)
    parser.add_argument("--pack-q-rows", type=int, choices=(8, 16, 32), default=16)
    args = parser.parse_args()
    if bool(args.selected_library) != bool(args.selected_variant):
        parser.error("--selected-library and --selected-variant must be supplied together")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    owner, entry = load_library(args.library) if args.library is not None else compile_library(args.source)
    selected = None
    if args.selected_library is not None:
        selected_owner, selected_entry = load_library(args.selected_library)
        selected = selected_entry, CONFIGS[args.selected_variant]
    lengths = args.keys or [32768]
    for keys in lengths:
        out = args.out if len(lengths) == 1 else args.out.with_name(f"{args.out.stem}-{keys}.json")
        benchmark(args, entry, owner, keys, out, selected)


if __name__ == "__main__":
    main()
