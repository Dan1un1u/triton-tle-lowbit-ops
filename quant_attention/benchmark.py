"""Measure low-bit operators against FP16 device baselines."""

import argparse
import importlib.metadata
import json
import math
import statistics
from pathlib import Path

import torch

from .tensors import QuantizedRows, dequantize_rows, quantize_rows


def time_pair(runtime, baseline, candidate, warmup, repeats):
    operations = {"fp16": baseline, "low_bit": candidate}
    for _ in range(warmup):
        baseline()
        candidate()
    runtime.synchronize()
    samples = {key: [] for key in operations}
    for i in range(repeats):
        order = ("fp16", "low_bit") if i % 2 == 0 else ("low_bit", "fp16")
        for key in order:
            start, end = runtime.Event(enable_timing=True), runtime.Event(enable_timing=True)
            start.record()
            operations[key]()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end))
    return {key: statistics.median(values) for key, values in samples.items()}


def capture_graph(runtime, operation):
    graph = runtime.CUDAGraph() if runtime is torch.cuda else runtime.NPUGraph()
    with runtime.graph(graph):
        output = operation()
    return graph, output


def packed_heads(tensor):
    batch, heads, tokens, width = tensor.shape
    return tensor.transpose(1, 2).reshape(batch * tokens, heads, width).contiguous()


def make_paged_candidate(args, rng, fp, value_head_scales=None):
    from .attention import low_bit_paged_attention
    from .cache import quantize_qkv_to_paged, quantize_token_heads, view_reserved_kv_page, write_paged_kv

    batch, heads, queries = args.batch, args.heads, args.queries
    q_fp, k_fp, v_fp = fp
    blocks = math.ceil(args.keys / args.page_size)
    pages = batch * blocks
    table = torch.randperm(pages, generator=rng).reshape(batch, blocks).to(device=args.device, dtype=torch.int32)
    key_positions = torch.arange(args.keys, device=args.device)
    slots = table[:, key_positions // args.page_size].long() * args.page_size + key_positions % args.page_size
    prefix = args.keys - queries if args.include_kv_update else args.keys
    resident_slots = slots[:, :prefix].reshape(-1)
    lengths = torch.full((batch,), args.keys, device=args.device, dtype=torch.int32)
    offsets = torch.arange(batch + 1, device=args.device, dtype=torch.int32) * queries
    q_vendor = packed_heads(q_fp)
    page_shape = (pages, args.page_size, args.kv_heads, args.dim)
    native_pages = torch.zeros((2, *page_shape), device=args.device, dtype=torch.float16)
    kc, vc = (view_reserved_kv_page(page, args.bits) for page in native_pages)
    if prefix:
        write_paged_kv(packed_heads(k_fp[:, :, :prefix]), packed_heads(v_fp[:, :, :prefix]), resident_slots, kc, vc,
                       value_head_scales=value_head_scales)
    if args.include_kv_update:
        k_update, v_update = (packed_heads(item[:, :, prefix:]) for item in (k_fp, v_fp))
        update_slots = slots[:, prefix:].reshape(-1).to(torch.int32)
    else:
        prepared_q = quantize_token_heads(q_vendor, bits=args.bits)
    out = torch.empty((batch * queries, heads, args.dim), dtype=torch.float16, device=args.device)
    fold_scale = getattr(args, "value_scale", "token") == "head-folded"

    def candidate():
        if args.include_kv_update:
            query = quantize_qkv_to_paged(q_vendor, k_update, v_update, update_slots, kc, vc,
                                         value_head_scales=value_head_scales)
        else:
            query = prepared_q
        return low_bit_paged_attention(query, kc, vc, table, lengths, offsets, max_query_len=queries,
                                       max_seq_len=args.keys, block_queries=args.block_queries,
                                       block_keys=args.block_keys, keys_per_split=args.keys_per_split,
                                       grouped_decode=not args.ungrouped_decode, pv_int8=not args.fp16_pv,
                                       log2=args.log2, out=out, reuse_value_sums=args.reuse_value_sums,
                                       stage_active_kv=getattr(args, "stage_active_kv", False),
                                       num_stages=getattr(args, "num_stages", None), fold_value_scale=fold_scale,
                                       num_warps=getattr(args, "num_warps", 4),
                                       transpose_value_pages=getattr(args, "transpose_value_pages", False),
                                       query_head_group=getattr(args, "query_head_group", 1),
                                       value_head_scales=value_head_scales if fold_scale else None)

    native_flash = getattr(args, "native_paged_flash", False)
    if not args.device.startswith("npu") and not native_flash:
        return candidate, None

    def fp16_cache(data):
        cache = torch.zeros(page_shape, dtype=data.dtype, device=data.device)
        if prefix:
            cache.flatten(0, 1).index_copy_(0, resident_slots, packed_heads(data[:, :, :prefix]))
        return cache

    k_pages, v_pages = fp16_cache(k_fp), fp16_cache(v_fp)
    if native_flash:
        from ixformer.contrib.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

        k_native, v_native = (page.transpose(1, 2).contiguous() for page in (k_pages, v_pages))
        kv_offsets = torch.arange(batch + 1, device=args.device, dtype=torch.int32) * args.keys
        fp_out = torch.empty_like(q_vendor)
        if args.include_kv_update:
            page_indices = update_slots.long() // args.page_size
            page_offsets = update_slots.long() % args.page_size

        def baseline():
            if args.include_kv_update:
                k_native[page_indices, :, page_offsets, :] = k_update
                v_native[page_indices, :, page_offsets, :] = v_update
            flash_attn_varlen_func(
                q_vendor, k_native, v_native, offsets, kv_offsets, queries, args.keys,
                block_table=table, softmax_scale=args.dim ** -0.5, causal=True, out=fp_out,
            )
            return fp_out

        return candidate, baseline

    import torch_npu

    k_vendor, v_vendor = k_pages.flatten(2), v_pages.flatten(2)
    mask = torch.ones((2048, 2048), device=args.device, dtype=torch.bool).triu(1) if queries > 1 else None
    cumulative = [queries * (index + 1) for index in range(batch)]

    def baseline():
        if args.include_kv_update:
            torch_npu._npu_reshape_and_cache(key=k_update, value=v_update, key_cache=k_pages, value_cache=v_pages,
                                             slot_indices=update_slots)
        return torch_npu.npu_fused_infer_attention_score(
            q_vendor, k_vendor, v_vendor, block_table=table, block_size=args.page_size, input_layout="TND",
            atten_mask=mask, num_heads=heads, num_key_value_heads=args.kv_heads, scale=args.dim ** -0.5,
            actual_seq_lengths=cumulative, actual_seq_lengths_kv=[args.keys] * batch,
            sparse_mode=3 if queries > 1 else 0,
        )[0]

    return candidate, baseline


def check_attention(args, fp, quantized, vendor, low_bit):
    from .reference import attention_reference, relative_l2

    heads = slice(None, None, args.heads // args.kv_heads)
    positions = sorted({0, args.queries // 2, args.queries - 1})
    q_fp, k_fp, v_fp = fp
    q, k, v = quantized
    expected_vendor, expected_low_bit = [], []
    scale = args.dim ** -0.5
    pv_reference = dict(block_keys=args.block_keys, fp16_pv_operands=args.fp16_pv and not args.log2,
                        keys_per_split=args.keys_per_split,
                        fold_value_scale=getattr(args, "value_scale", "token") == "head-folded")
    with torch.no_grad():
        for position in positions:
            end = args.keys - args.queries + position + 1
            query = q_fp[:, heads, position:position + 1].float()
            keys = k_fp[:, :, :end].float()
            values = v_fp[:, :, :end].float()
            weights = torch.softmax(torch.matmul(query, keys.transpose(-1, -2)) * scale, dim=-1)
            expected_vendor.append((weights @ values).to(torch.float16))

            qr = QuantizedRows(q.codes[:, heads, position:position + 1].contiguous(),
                               q.scales[:, heads, position:position + 1].contiguous(), q.width, q.bits)
            kr, vr = (QuantizedRows(rows.codes[:, :, :end].contiguous(), rows.scales[:, :, :end].contiguous(),
                                    rows.width, rows.bits) for rows in (k, v))
            expected_low_bit.append(attention_reference(qr, kr, vr, log2=args.log2, pv_int8=not args.fp16_pv,
                                                        output_dtype=torch.float16, **pv_reference))

    if args.paged and vendor.ndim == 3:
        vendor = vendor.view(args.batch, args.queries, args.heads, args.dim).transpose(1, 2)
    if args.paged:
        low_bit = low_bit.view(args.batch, args.queries, args.heads, args.dim).transpose(1, 2)
    fp16_error = relative_l2(vendor[:, heads, positions], torch.cat(expected_vendor, dim=2))
    distances = {
        "low_bit_relative_l2": relative_l2(low_bit[:, heads, positions], torch.cat(expected_low_bit, dim=2)),
    }
    if getattr(args, "full_reference", False):
        expected = attention_reference(*quantized, causal=True, log2=args.log2, pv_int8=not args.fp16_pv,
                                       row_chunk=64, output_dtype=torch.float16, **pv_reference)
        distances["low_bit_full_relative_l2"] = relative_l2(low_bit, expected)
    passed = all(math.isfinite(error) and error < 0.01 for error in distances.values())
    return {
        "sampled_query_positions": positions,
        "sampled_heads_per_request": args.kv_heads,
        "fp16_relative_l2": fp16_error,
        "fp16_baseline_matches_reference": math.isfinite(fp16_error) and fp16_error < 0.01,
        **distances,
        "relative_l2_below_1_percent": passed,
    }


def make_attention_case(args, rng):
    from .attention import low_bit_attention

    shape_q = (args.batch, args.heads, args.queries, args.dim)
    shape_kv = (args.batch, args.kv_heads, args.keys, args.dim)
    fp = tuple(torch.randn(shape, generator=rng).to(device=args.device, dtype=torch.float16)
               for shape in (shape_q, shape_kv, shape_kv))
    q_fp, k_fp, v_fp = fp
    q, k, v = (quantize_rows(tensor, args.bits) for tensor in fp)
    value_head_scales = None
    if getattr(args, "value_scale", "token") != "token":
        # Calibrate once outside timing and give both variants the same INT8 codes.
        maximum = v_fp.float().abs().amax(dim=(0, 2, 3))
        value_head_scales = torch.where(maximum > 0, maximum / 127.0, 1.0)
        scale = value_head_scales[None, :, None]
        codes = (v_fp.float() / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
        v = QuantizedRows(codes.contiguous(), scale.expand(v_fp.shape[:-1]).contiguous(), args.dim, 8)
    out = torch.empty_like(q_fp)

    def candidate():
        return low_bit_attention(q, k, v, causal=True, block_queries=args.block_queries,
                                 block_keys=args.block_keys, keys_per_split=args.keys_per_split,
                                 grouped_decode=not args.ungrouped_decode, pv_int8=not args.fp16_pv,
                                 log2=args.log2, out=out)

    if args.paged:
        candidate, paged_baseline = make_paged_candidate(args, rng, fp, value_head_scales)
        if paged_baseline is not None:
            checks = check_attention(args, fp, (q, k, v), paged_baseline(), candidate())
            if getattr(args, "native_paged_flash", False):
                if not checks["fp16_baseline_matches_reference"]:
                    raise RuntimeError(f"ixFormer FP16 paged baseline failed reference check: {checks}")
                provider = "ixFormer flash_attn_varlen_func (FP16 paged)"
                if args.include_kv_update:
                    provider = "PyTorch KV page update + " + provider
            else:
                provider = "CANN paged FusedInferAttentionScore (TND)"
                if args.include_kv_update:
                    provider = "CANN reshape-and-cache + paged FusedInferAttentionScore (TND)"
            return provider, paged_baseline, candidate, checks

    if args.device.startswith("npu"):
        import torch_npu

        mask = torch.ones((2048, 2048), device=args.device, dtype=torch.bool).triu(1) if args.queries > 1 else None

        def baseline():
            return torch_npu.npu_fused_infer_attention_score(
                q_fp, k_fp, v_fp, atten_mask=mask, num_heads=args.heads, num_key_value_heads=args.kv_heads,
                input_layout="BNSD", scale=args.dim ** -0.5, actual_seq_lengths=[args.queries] * args.batch,
                actual_seq_lengths_kv=[args.keys] * args.batch, sparse_mode=3 if args.queries > 1 else 0,
            )[0]

        checks = check_attention(args, fp, (q, k, v), baseline(), candidate())
        return "CANN FusedInferAttentionScore (BNSD)", baseline, candidate, checks

    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.bias import causal_lower_right

    bias = causal_lower_right(args.queries, args.keys) if 1 < args.queries < args.keys else None
    if args.include_kv_update:
        k_dense, v_dense = k_fp.clone(), v_fp.clone()
        k_tail, v_tail = (item[:, :, -args.queries:] for item in (k_dense, v_dense))
        k_tail.zero_()
        v_tail.zero_()
    else:
        k_dense, v_dense = k_fp, v_fp

    def baseline():
        if args.include_kv_update:
            k_tail.copy_(k_fp[:, :, -args.queries:])
            v_tail.copy_(v_fp[:, :, -args.queries:])
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(
                q_fp, k_dense, v_dense, attn_mask=bias, is_causal=args.queries == args.keys,
                enable_gqa=args.heads != args.kv_heads,
            )

    provider = "PyTorch dense copy + FlashAttention SDPA" if args.include_kv_update else "PyTorch FlashAttention SDPA"
    checks = check_attention(args, fp, (q, k, v), baseline(), candidate())
    return provider, baseline, candidate, checks


def make_softmax_case(args, rng):
    from .reference import log2_softmax_reference, relative_l2, softmax_reference
    from .softmax import log2_softmax, low_bit_softmax

    rows = torch.randn((args.rows, args.keys), generator=rng).to(args.device)
    quant = quantize_rows(rows, args.bits)
    logits_fp = dequantize_rows(quant).half()
    out = torch.empty_like(logits_fp)
    fp_out = torch.empty_like(logits_fp)
    baseline_name = "CANN Softmax via aten::_softmax.out" if args.device.startswith("npu") else "PyTorch CUDA Softmax"
    nr64 = getattr(args, "nr64", False)

    def baseline():
        return torch.ops.aten._softmax.out(logits_fp, -1, False, out=fp_out)

    def candidate():
        if args.log2:
            return log2_softmax(quant, out=out, tiled=args.log2_tiled, nr64=nr64)
        return low_bit_softmax(quant, out=out)

    fp_reference = torch.softmax(logits_fp.float(), dim=-1).half()
    if args.log2:
        expected = log2_softmax_reference(quant, output_dtype=torch.float16, nr64=nr64)
    else:
        expected = softmax_reference(quant, output_dtype=torch.float16)
    fp_error = relative_l2(baseline(), fp_reference)
    low_bit_error = relative_l2(candidate(), expected)
    checks = {
        "fp16_relative_l2": fp_error,
        "fp16_baseline_matches_reference": math.isfinite(fp_error) and fp_error < 0.01,
        "low_bit_relative_l2": low_bit_error,
        "relative_l2_below_1_percent": math.isfinite(low_bit_error) and low_bit_error < 0.01,
    }
    return baseline_name, baseline, candidate, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--operator", choices=("attention", "softmax"), required=True)
    parser.add_argument("--bits", choices=(4, 8), type=int, default=8)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--queries", type=int, default=2048)
    parser.add_argument("--keys", type=int, default=2048)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--native-paged-flash", action="store_true",
                        help="use the Iluvatar ixFormer FP16 paged attention baseline")
    parser.add_argument("--include-kv-update", action="store_true",
                        help="also time new-token cache writes and the low-bit path's QKV quantization")
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--block-queries", type=int, default=32)
    parser.add_argument("--block-keys", type=int, default=64)
    parser.add_argument("--keys-per-split", type=int)
    parser.add_argument("--ungrouped-decode", action="store_true")
    parser.add_argument("--fp16-pv", action="store_true")
    parser.add_argument("--reuse-value-sums", action="store_true",
                        help="precompute one INT32 V-code sum for each paged KV tile")
    parser.add_argument("--stage-active-kv", action="store_true",
                        help="copy active pages to compact INT8 storage, widening INT4 without requantization")
    parser.add_argument("--num-stages", type=int, help="override the paged kernel pipeline depth")
    parser.add_argument("--num-warps", type=int, default=4, help="warps per program in the paged kernel")
    parser.add_argument("--query-head-group", type=int, default=1,
                        help="number of query heads sharing one KV head within a prefill tile")
    parser.add_argument("--transpose-value-pages", action="store_true",
                        help="prepare transposed INT8 V pages for floating PV inside the timed call")
    parser.add_argument("--value-scale", choices=("token", "head", "head-folded"), default="token",
                        help="compare per-token V scales with a fixed V head scale applied inside or after PV")
    parser.add_argument("--log2", action="store_true")
    parser.add_argument("--log2-tiled", action="store_true",
                        help="use the three-pass 2K tiling for long log2 Softmax rows")
    parser.add_argument("--nr64", action="store_true", help="use the legacy Q30 Newton reciprocal and UINT8 probabilities")
    parser.add_argument("--full-reference", action="store_true",
                        help="also check all low-bit Attention outputs against the PyTorch reference before timing")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--graph", action="store_true", help="compare graph replay on CUDA or NPU")
    parser.add_argument("--cuda-graph", action="store_true", help="compare graph replay on CUDA")
    parser.add_argument("--require-task-ratio", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 2:
        parser.error("expected a positive warmup and at least two samples per path")
    if (args.log2_tiled or args.nr64) and (args.operator != "softmax" or not args.log2):
        parser.error("--log2-tiled and --nr64 require --operator softmax --log2")
    if args.full_reference and args.operator != "attention":
        parser.error("--full-reference requires --operator attention. Softmax already checks all outputs.")
    if args.operator == "attention":
        if not 0 < args.queries <= args.keys:
            parser.error("causal attention needs 0 < queries <= keys")
        if min(args.batch, args.heads, args.kv_heads, args.dim) < 1 or args.heads % args.kv_heads:
            parser.error("use positive attention sizes and a whole number of query heads per KV head")
    if args.paged and (args.operator != "attention" or args.page_size < 1):
        parser.error("--paged needs attention and a positive page size")
    if args.native_paged_flash and (not args.paged or not args.device.startswith("cuda")):
        parser.error("--native-paged-flash requires --paged attention on a CUDA-compatible device")
    if args.include_kv_update and not args.paged:
        parser.error("--include-kv-update requires --paged attention")
    if args.reuse_value_sums and (not args.paged or args.fp16_pv):
        parser.error("--reuse-value-sums requires --paged attention with INT8 PV")
    if args.stage_active_kv and not args.paged:
        parser.error("--stage-active-kv requires --paged attention")
    if args.num_stages is not None and (not args.paged or args.num_stages < 1):
        parser.error("--num-stages requires paged attention and a positive stage count")
    if args.num_warps < 1 or args.num_warps & (args.num_warps - 1) or (args.num_warps != 4 and not args.paged):
        parser.error("--num-warps must be a positive power of two and requires paged attention to change")
    if args.query_head_group < 1 or (args.query_head_group != 1 and (not args.paged or args.queries == 1)):
        parser.error("--query-head-group must be positive and requires paged prefill to change")
    if args.value_scale != "token" and (not args.paged or not args.fp16_pv or args.bits != 8):
        parser.error("a fixed head scale requires --paged --fp16-pv --bits 8")
    if args.transpose_value_pages and (not args.paged or not args.fp16_pv or args.bits != 8
                                       or args.stage_active_kv or args.value_scale != "token"):
        parser.error("--transpose-value-pages requires paged INT8 inputs, FP16 PV and per-token V scales")
    is_npu = args.device.startswith("npu")
    is_cuda = args.device.startswith("cuda")
    if args.cuda_graph and not is_cuda:
        parser.error("--cuda-graph requires the CUDA backend")
    if args.graph and not (is_npu or is_cuda):
        parser.error("--graph requires the CUDA or NPU backend")
    if is_npu:
        import torch_npu
    import triton

    runtime = torch.npu if is_npu else torch.cuda
    device = torch.device(args.device)
    if device.index is not None:
        runtime.set_device(device)
    rng = torch.Generator().manual_seed(20261128)
    if args.operator == "attention":
        provider, baseline, candidate, checks = make_attention_case(args, rng)
    else:
        provider, baseline, candidate, checks = make_softmax_case(args, rng)
    try:
        flagtree = importlib.metadata.version("flagtree")
    except importlib.metadata.PackageNotFoundError:
        flagtree = None
    report = {
        "settings": {key: val for key, val in vars(args).items() if key != "output"},
        "chip": runtime.get_device_name(),
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "flagtree": flagtree,
        "target": str(triton.runtime.driver.active.get_current_target()),
        "baseline": provider,
        "scope": "projected_qkv_with_cache_update" if args.include_kv_update else "prepared_inputs",
        "checked_outputs": checks,
    }
    if is_npu:
        report["torch_npu"] = torch_npu.__version__
    if args.operator == "attention":
        report["phase"] = "decode" if args.queries == 1 else "prefill"
    output_matches = checks["relative_l2_below_1_percent"] and checks.get("fp16_baseline_matches_reference", True)
    timed_baseline, timed_candidate = baseline, candidate
    if output_matches and (args.graph or args.cuda_graph):
        verified_baseline = baseline().clone()
        verified_candidate = candidate().clone()
        runtime.synchronize()
        # The original callables own inputs whose addresses the graphs replay.
        baseline_graph, baseline_output = capture_graph(runtime, baseline)
        candidate_graph, candidate_output = capture_graph(runtime, candidate)
        timed_baseline, timed_candidate = baseline_graph.replay, candidate_graph.replay
        timed_baseline()
        timed_candidate()
        runtime.synchronize()
        graph_matches = {
            "fp16": torch.equal(baseline_output, verified_baseline),
            "low_bit": torch.equal(candidate_output, verified_candidate),
        }
        checks["graph_replay_matches_verified_output"] = graph_matches
        if args.cuda_graph:
            checks["cuda_graph_matches_eager"] = graph_matches
        report["timing"] = "device_graph"
        output_matches = all(graph_matches.values())
    if output_matches:
        times = time_pair(runtime, timed_baseline, timed_candidate, args.warmup, args.repeats)
        ratio = times["low_bit"] / times["fp16"]
        report.update(median_ms=times, low_bit_over_fp16=ratio, speedup=1.0 / ratio,
                      time_ratio_at_most_83_percent=ratio <= 0.83)
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not output_matches or (args.require_task_ratio and not report["time_ratio_at_most_83_percent"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
