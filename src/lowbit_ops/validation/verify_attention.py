"""Verify the quantized operators against independent PyTorch calculations."""

import argparse
import itertools
import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch

from lowbit_ops.validation.compile_evidence import record_compilation
from lowbit_ops.validation.reference import attention_reference, log2_softmax_reference, relative_l2, softmax_reference
from lowbit_ops.quantization.tensors import QuantizedRows, quantize_rows, unpack_rows


def record(name, bits, actual, expected, details):
    error = relative_l2(actual, expected)
    result = {"name": name, "bits": bits, "relative_l2": error, **details}
    print(json.dumps(result), flush=True)
    if not math.isfinite(error) or error >= 0.01:
        raise AssertionError(f"{name} with {bits} bits failed the relative L2 gate: {error}")
    return result


def verify_softmax(device, rng, dtype, log2_tiled=False, nr64=False):
    from lowbit_ops.ops.softmax.kernels import log2_softmax, low_bit_softmax

    results = []
    tolerance = {torch.float32: 2e-5, torch.float16: 5e-4, torch.bfloat16: 4e-3}
    row_sums = torch.tensor([0., 1., 1., 1., 1.], device=device)
    for bits in (4, 8):
        for width in (1, 19, 1024, 32768, 32771):
            rows = torch.randn((5, width), generator=rng).to(device)
            rows[1].fill_(2.0)
            rows[3].fill_(-24.0)
            rows[3, 0] = 24.0
            rows[4, -1] = 48.0
            logits = quantize_rows(rows, bits)
            lengths = torch.tensor([0, width, max(width - 1, 1), width, max(width // 5, 1)],
                                   dtype=torch.int32, device=device)
            exact = low_bit_softmax(logits, lengths=lengths, output_dtype=dtype)
            expected = softmax_reference(logits, lengths=lengths, output_dtype=dtype)
            results.append(record("softmax", bits, exact, expected, {"width": width, "log2": False}))
            for legacy in ((False, True) if width == 19 else (False,)):
                actual = log2_softmax(logits, lengths=lengths, legacy_exp15=legacy, output_dtype=dtype)
                expected = log2_softmax_reference(logits, lengths=lengths, legacy_exp15=legacy, output_dtype=dtype)
                results.append(record("softmax", bits, actual, expected,
                                      {"width": width, "log2": True, "legacy_exp15": legacy}))
                torch.testing.assert_close(actual.float().sum(-1), row_sums, atol=tolerance[dtype], rtol=0)
            if log2_tiled and width > 2048:
                for legacy in (False, True):
                    actual = log2_softmax(logits, lengths=lengths, legacy_exp15=legacy, output_dtype=dtype, tiled=True)
                    expected = log2_softmax_reference(logits, lengths=lengths, legacy_exp15=legacy, output_dtype=dtype)
                    results.append(record("softmax_log2_tiled", bits, actual, expected,
                                          {"width": width, "log2": True, "legacy_exp15": legacy}))
                    torch.testing.assert_close(actual.float().sum(-1), row_sums, atol=tolerance[dtype], rtol=0)
            if nr64:
                actual = log2_softmax(logits, lengths=lengths, nr64=True, output_dtype=dtype)
                expected = log2_softmax_reference(logits, lengths=lengths, nr64=True, output_dtype=dtype)
                mismatches = ((actual.float() * 255).round() != (expected.float() * 255).round()).sum().item()
                results.append(record("softmax_log2_nr64", bits, actual, expected, {
                    "width": width, "log2": True, "probability_code_mismatches": mismatches,
                }))
    return results


def verify_attention(device, rng, dtype, long_prefill, block_queries, block_keys):
    from lowbit_ops.ops.attention.kernels import low_bit_attention

    results = []
    cases = [
        ("prefill", 2, 4, 2, 83, 83, 128, 128, True, None, None, False, True),
        ("gqa_tail", 1, 4, 1, 37, 130, 49, 33, False, None, None, False, True),
        ("chunk_log2", 1, 4, 2, 31, 151, 64, 64, True, 65, block_keys, True, True),
        ("decode_32k", 1, 4, 2, 1, 32768, 128, 128, True, None, None, False, True),
        ("grouped_decode_batch", 2, 16, 2, 1, 2051, 128, 128, True, None, 256, False, True),
        ("mixed_pv", 1, 2, 1, 23, 128, 64, 80, True, None, None, True, False),
    ]
    if long_prefill:
        cases.append(("prefill_32k", 1, 2, 1, 32768, 32768, 128, 128, True, None, None, False, True))
    for bits in (4, 8):
        for name, batch, heads, kv_heads, queries, keys, dim, value_dim, causal, start, split, log2, pv in cases:
            shapes = [(batch, heads, queries, dim), (batch, kv_heads, keys, dim), (batch, kv_heads, keys, value_dim)]
            q, k, v = (quantize_rows(torch.randn(shape, generator=rng).to(device), bits) for shape in shapes)
            options = {"causal": causal, "query_start": start, "log2": log2, "pv_int8": pv}
            actual = low_bit_attention(q, k, v, keys_per_split=split, output_dtype=dtype,
                                       block_queries=block_queries, block_keys=block_keys, **options)
            expected = attention_reference(q, k, v, output_dtype=dtype, block_keys=block_keys, **options)
            results.append(record(name, bits, actual, expected, {
                "queries": queries, "keys": keys, "heads": heads, "kv_heads": kv_heads,
                "log2": log2, "pv_int8": pv,
            }))
            if name == "gqa_tail":
                out = torch.empty(actual.numel() + 1, dtype=dtype, device=device)[1:].view_as(actual)
                actual = low_bit_attention(q, k, v, keys_per_split=block_keys, output_dtype=dtype,
                                           block_queries=block_queries, block_keys=block_keys, out=out, **options)
                if actual is not out:
                    raise AssertionError("split attention must return the supplied output buffer")
                results.append(record("gqa_tail_split", bits, out, expected, {
                    "queries": queries, "keys": keys, "value_width": value_dim, "keys_per_split": block_keys,
                }))
    return results


def _paged_expected(q, k, v, query_counts, key_counts, order, dtype, block_keys, log2):
    queries = list(itertools.accumulate(query_counts, initial=0))
    keys = list(itertools.accumulate(key_counts, initial=0))
    outputs = []
    for request, source in enumerate(order):
        if not query_counts[request]:
            continue

        def dense(rows, start, end):
            return QuantizedRows(rows.codes[start:end].transpose(0, 1).unsqueeze(0).contiguous(),
                                 rows.scales[start:end].transpose(0, 1).unsqueeze(0).contiguous(),
                                 rows.width, rows.bits)

        q_ref = dense(q, queries[request], queries[request + 1])
        k_ref = dense(k, keys[source], keys[source + 1])
        v_ref = dense(v, keys[source], keys[source + 1])
        expected = attention_reference(q_ref, k_ref, v_ref, causal=True, log2=log2,
                                       output_dtype=dtype, block_keys=block_keys)
        outputs.append(expected[0].transpose(0, 1))
    return torch.cat(outputs, dim=0)


def verify_paged(device, rng, dtype, long_prefill, block_queries, block_keys):
    from lowbit_ops.ops.attention.kernels import low_bit_paged_attention
    from lowbit_ops.ops.attention.cache import allocate_paged_kv, quantize_token_heads, write_paged_kv

    results = []
    source_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float16
    cases = [
        ("paged_ragged_prefill", (69, 257, 73), (7, 31, 1), 49, 33, 4, 2, True, 16),
        ("paged_chunk_32k", (32768, 511), (13, 33), 128, 128, 4, 2, False, 128),
        ("paged_decode_32k", (32768, 3074, 1, 201), (1, 1, 0, 1), 128, 128, 16, 2, False, 128),
    ]
    if long_prefill:
        cases.append(("paged_prefill_32k", (32768,), (32768,), 128, 128, 2, 1, False, 128))
    for name, key_counts, query_counts, dim, value_dim, heads, kv_heads, log2, page_size in cases:
        page_counts = [math.ceil(length / page_size) for length in key_counts]
        page_count = sum(page_counts) + 3
        physical_pages = torch.randperm(page_count, generator=rng).tolist()
        tables, slots, cursor = [], [], 0
        for length, count in zip(key_counts, page_counts):
            pages = physical_pages[cursor:cursor + count]
            cursor += count
            tables.append(pages + [-1] * (max(page_counts) - count))
            slots += [pages[i // page_size] * page_size + i % page_size for i in range(length)]
        table = torch.full((len(key_counts), max(page_counts) + 2), -1, dtype=torch.int32, device=device)
        table[:, 1:-1] = torch.tensor(tables, dtype=torch.int32, device=device)
        table = table[:, 1:-1]
        seq_lens = torch.tensor(key_counts, dtype=torch.int32, device=device)
        offsets = torch.tensor(list(itertools.accumulate(query_counts, initial=0)), dtype=torch.int32, device=device)
        slot_mapping = torch.tensor(slots + [-1], dtype=torch.int64, device=device)
        # The head slice exercises the non-contiguous view produced by fused QKV projection.
        k = torch.randn((len(slots) + 1, kv_heads * 2, dim), generator=rng).to(device, source_dtype)[:, ::2]
        v = torch.randn((len(slots) + 1, kv_heads * 2, value_dim), generator=rng).to(device, source_dtype)[:, ::2]
        q = torch.randn((sum(query_counts), heads * 2, dim), generator=rng).to(device, source_dtype)[:, ::2]
        for bits in (4, 8):
            kc, vc = allocate_paged_kv(page_count, page_size, kv_heads, dim, value_dim, bits=bits, device=device)
            for cache in (kc, vc):
                cache.codes.fill_(31)
                cache.scales.fill_(9)
            boundary = len(slots) // 2
            write_paged_kv(k[:boundary], v[:boundary], slot_mapping[:boundary], kc, vc)
            write_paged_kv(k[boundary:], v[boundary:], slot_mapping[boundary:], kc, vc)
            q_codes = quantize_token_heads(q, bits)
            qr, kr, vr = (quantize_rows(source, bits) for source in (q, k[:-1], v[:-1]))
            torch.testing.assert_close(q_codes.codes, qr.codes)
            torch.testing.assert_close(q_codes.scales, qr.scales)
            for cache, reference in ((kc, kr), (vc, vr)):
                all_codes = cache.codes.flatten(0, 1)
                all_scales = cache.scales.flatten(0, 1)
                indices = slot_mapping[:-1]
                torch.testing.assert_close(all_codes[indices], reference.codes)
                torch.testing.assert_close(all_scales[indices], reference.scales)
                untouched = physical_pages[-1] * page_size
                torch.testing.assert_close(all_codes[untouched], torch.full_like(all_codes[untouched], 31))
                torch.testing.assert_close(all_scales[untouched], torch.full_like(all_scales[untouched], 9))

            options = {"max_query_len": max(query_counts), "max_seq_len": max(key_counts), "log2": log2,
                       "block_queries": block_queries, "block_keys": block_keys, "output_dtype": dtype}
            actual = low_bit_paged_attention(q_codes, kc, vc, table, seq_lens, offsets, **options)
            expect = _paged_expected(qr, kr, vr, query_counts, key_counts, range(len(key_counts)), dtype, block_keys, log2)
            details = {"query_counts": query_counts, "key_counts": key_counts, "page_size": page_size, "log2": log2}
            results.append(record(name, bits, actual, expect, details))

            reused = low_bit_paged_attention(q_codes, kc, vc, table, seq_lens, offsets, reuse_value_sums=True, **options)
            reuse_details = {**details, "relative_l2_vs_direct": relative_l2(reused, actual)}
            results.append(record(f"{name}_reused_sums", bits, reused, expect, reuse_details))

            staged = low_bit_paged_attention(q_codes, kc, vc, table, seq_lens, offsets,
                                            reuse_value_sums=True, stage_active_kv=True, **options)
            stage_details = {**details, "relative_l2_vs_direct": relative_l2(staged, actual)}
            results.append(record(f"{name}_staged_kv", bits, staged, expect, stage_details))

            if name == "paged_chunk_32k" and bits == 8 and device.startswith("cuda") and page_size % block_keys == 0:
                sparse_table = table.clone()
                sparse_table[0, 1] = page_count
                sparse_table[1, 0] = -1
                direct = low_bit_paged_attention(q_codes, kc, vc, sparse_table, seq_lens, offsets,
                                                 pv_int8=False, **options)
                tiled = low_bit_paged_attention(q_codes, kc, vc, sparse_table, seq_lens, offsets,
                                                pv_int8=False, transpose_value_pages=True, **options)
                results.append(record("paged_block_load_with_invalid_pages", bits, tiled, direct, details))
                split_options = dict(options, pv_int8=False, transpose_value_pages=True, keys_per_split=4096)
                split = low_bit_paged_attention(q_codes, kc, vc, sparse_table, seq_lens, offsets, **split_options)
                grouped = low_bit_paged_attention(q_codes, kc, vc, sparse_table, seq_lens, offsets,
                                                  query_head_group=heads // kv_heads, **split_options)
                results.append(record("paged_grouped_prefill_with_invalid_pages", bits, grouped, split, details))

            if name == "paged_ragged_prefill":
                sparse_table = table.clone()
                sparse_table[0, 1] = -1
                sparse_table[1, 0] = sparse_table[2, 0]
                sparse_direct = low_bit_paged_attention(q_codes, kc, vc, sparse_table, seq_lens, offsets, **options)
                sparse_staged = low_bit_paged_attention(q_codes, kc, vc, sparse_table, seq_lens, offsets,
                                                       reuse_value_sums=True, stage_active_kv=True, **options)
                results.append(record("paged_staged_hole_and_shared_page", bits, sparse_staged, sparse_direct,
                                      {"reference": "the original page table path", "page_size": page_size}))

            if name == "paged_decode_32k":
                padded_lengths = seq_lens.clone()
                padded_lengths[0] = 0
                padded_expected = expect.clone()
                padded_expected[0].zero_()
                padded = torch.full_like(actual, 123)
                low_bit_paged_attention(q_codes, kc, vc, table, padded_lengths, offsets,
                                        keys_per_split=max(key_counts), out=padded, **options)
                torch.testing.assert_close(padded[0], padded_expected[0])
                results.append(record("paged_decode_no_kv_unsplit", bits, padded, padded_expected,
                                      {**details, "empty_requests": [0]}))

            if name == "paged_decode_32k" and device.startswith("cuda"):
                graph = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    replay_output = low_bit_paged_attention(q_codes, kc, vc, table, seq_lens, offsets,
                                                             reuse_value_sums=True, stage_active_kv=True, **options)
                order = [1, 0, 2, 3]
                idx = torch.tensor(order, device=device)
                original_lengths = seq_lens.clone()
                table.copy_(table[idx])
                seq_lens.copy_(original_lengths[idx])
                graph.replay()
                expect = _paged_expected(qr, kr, vr, query_counts, key_counts, order, dtype, block_keys, log2)
                results.append(record("paged_decode_graph_replay", bits, replay_output, expect,
                                      {**details, "stage_active_kv": True}))
                seq_lens[0] = 0
                graph.replay()
                padded_expected = expect.clone()
                padded_expected[0].zero_()
                torch.testing.assert_close(replay_output[0], padded_expected[0])
                results.append(record("paged_decode_no_kv_graph_replay", bits, replay_output, padded_expected,
                                      {**details, "stage_active_kv": True, "empty_requests": [0]}))
                table.copy_(table[idx])
                seq_lens.copy_(original_lengths)
    return results


def verify_static_decode_graph(device, rng, dtype, runtime, graph_class, bits, mode):
    from lowbit_ops.ops.attention.cache import view_reserved_kv_page, write_paged_kv
    from lowbit_ops.integrations.vllm.ascend_910c.attention import forward_reserved_paged

    context, page_size, heads, kv_heads, dim = 2049, 128, 4, 2, 128
    pages = math.ceil(context / page_size)
    ordered = torch.arange(pages, 0, -1, dtype=torch.int32, device=device)
    positions = torch.arange(context, device=device)
    actual_slots = (ordered[positions // page_size] * page_size + positions % page_size).long()
    key, value = (torch.randn((context, kv_heads, dim), generator=rng).to(device, dtype) for _ in range(2))
    query = torch.randn((2, heads, dim), generator=rng).to(device, dtype)
    next_query = torch.randn((2, heads, dim), generator=rng).to(device, dtype)
    storage = tuple(torch.zeros((pages + 1, page_size, kv_heads, dim), dtype=dtype, device=device)
                    for _ in range(2))
    key_cache, value_cache = (view_reserved_kv_page(tensor, bits) for tensor in storage)
    write_paged_kv(key[:-1], value[:-1], actual_slots[:-1], key_cache, value_cache)

    block_table = torch.full((2, pages), -1, dtype=torch.int32, device=device)
    block_table[0, 0] = 0
    lengths = torch.tensor([1, 0], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    slots = torch.tensor([0, -1], dtype=torch.int64, device=device)
    key_input, value_input = key[:2].clone(), value[:2].clone()
    output = torch.empty((2, heads * dim), dtype=dtype, device=device)

    def run():
        return forward_reserved_paged(
            query, key_input, value_input, storage, block_table, lengths, offsets, slots, output,
            num_actual_tokens=1, max_query_len=1, max_seq_len=1, scale=dim ** -0.5, bits=bits,
            decode_mode=mode, static_decode=True,
        )

    run()
    runtime.synchronize()
    print(f"FLAGOS_VERIFY_STATIC_DECODE device={device} bits={bits} mode={mode} phase=capture", flush=True)
    graph = graph_class()
    with runtime.graph(graph):
        run()
    query.copy_(next_query)
    key_input[0].copy_(key[-1])
    value_input[0].copy_(value[-1])
    block_table[0].copy_(ordered)
    lengths[0] = context
    slots[0].copy_(actual_slots[-1])
    output.fill_(123)
    print(f"FLAGOS_VERIFY_STATIC_DECODE device={device} bits={bits} mode={mode} phase=replay", flush=True)
    graph.replay()
    runtime.synchronize()

    kr, vr = (quantize_rows(tensor, bits) for tensor in (key, value))
    page, offset = actual_slots[-1:] // page_size, actual_slots[-1:] % page_size
    for cache, reference in ((key_cache, kr), (value_cache, vr)):
        torch.testing.assert_close(cache.codes[page, offset], reference.codes[-1:])
        torch.testing.assert_close(cache.scales[page, offset], reference.scales[-1:])
    block_keys = 32 if device.startswith("npu") else 64
    expected = _paged_expected(quantize_rows(query[:1], bits), kr, vr, [1], [context], [0], dtype, block_keys, False)
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]), rtol=0, atol=0)
    return record("vllm_static_decode_graph_extent", bits, output[:1].view(1, heads, dim), expected,
                  {"capture_keys": 1, "replay_keys": context, "padded_requests": 1, "decode_mode": mode})


def verify_vllm_bridge(device, rng, dtype, prefill_mode=None, decode_mode=None, graph_replay=False):
    from lowbit_ops.ops.attention.cache import view_reserved_kv_page, write_paged_kv
    from lowbit_ops.integrations.vllm.ascend_910c.attention import forward_reserved_paged

    page_size, heads, kv_heads, dim = 128, 4, 2, 128
    prefill_end, prefix = 32768, 32703
    keys = prefill_end + 2
    blocks = math.ceil(keys / page_size)
    source_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float16
    key, value = (torch.randn((keys, kv_heads * 2, dim), generator=rng).to(device, source_dtype)[:, ::2]
                  for _ in range(2))
    q_prefill = torch.randn((prefill_end - prefix + 2, heads * 2, dim), generator=rng).to(device, source_dtype)[:, ::2]
    q_decode, q_next = (torch.randn((1, heads, dim), generator=rng).to(device, source_dtype) for _ in range(2))
    positions = torch.arange(keys, device=device)
    is_cuda = device.startswith("cuda")
    block_keys = 32 if device.startswith("npu") else 64
    prefill_modes = ("reused", "staged") if prefill_mode is None and is_cuda else ()
    if prefill_mode in ("reused", "staged"):
        prefill_modes = (prefill_mode,)
    decode_modes = ("split512",) if decode_mode == "split512" or (decode_mode is None and is_cuda) else ()
    if is_cuda:
        runtime, graph_class = torch.cuda, torch.cuda.CUDAGraph
    elif graph_replay:
        runtime, graph_class = torch.npu, torch.npu.NPUGraph
    graph_modes = ("direct", *decode_modes) if is_cuda or graph_replay else ()
    results = []
    for bits in (4, 8):
        block_table = torch.arange(blocks, 0, -1, dtype=torch.int32, device=device).reshape(1, -1)
        slots = (block_table[0, positions // page_size] * page_size + positions % page_size).long()
        storage = tuple(torch.zeros((blocks + 1, page_size, kv_heads, dim), dtype=source_dtype, device=device)
                        for _ in range(2))
        k_cache, v_cache = (view_reserved_kv_page(page, bits) for page in storage)
        write_paged_kv(key[:prefix], value[:prefix], slots[:prefix], k_cache, v_cache)
        torch.testing.assert_close(storage[0][0].view(torch.uint8), torch.zeros_like(storage[0][0].view(torch.uint8)))
        kr, vr = (quantize_rows(data, bits) for data in (key, value))
        for stage, query, first, stop in (("prefill", q_prefill, prefix, prefill_end),
                                          ("decode", q_decode, prefill_end, prefill_end + 1)):
            if stage == "decode":
                source_page = blocks - (prefill_end - 1) // page_size
                for pages in storage:
                    pages[0].copy_(pages[source_page])
                    torch.testing.assert_close(pages[0].view(torch.uint8), pages[source_page].view(torch.uint8))
                block_table[0, (prefill_end - 1) // page_size] = 0
            count = stop - first
            out = torch.full((query.shape[0], heads * dim), 123, device=device, dtype=source_dtype)
            lengths = torch.tensor([stop], dtype=torch.int32, device=device)
            offsets = torch.tensor([0, count], dtype=torch.int32, device=device)
            result = forward_reserved_paged(query, key[first:stop], value[first:stop], storage, block_table,
                                            lengths, offsets, slots[first:stop], out, num_actual_tokens=count,
                                            max_query_len=count, max_seq_len=stop, scale=dim ** -0.5, bits=bits)
            assert result is out
            torch.testing.assert_close(out[count:], torch.zeros_like(out[count:]))
            written_slots = slots[first:stop]
            page, offset = written_slots // page_size, written_slots % page_size
            for cache, reference in ((k_cache, kr), (v_cache, vr)):
                torch.testing.assert_close(cache.codes[page, offset], reference.codes[first:stop])
                torch.testing.assert_close(cache.scales[page, offset], reference.scales[first:stop])
            qr = quantize_rows(query[:count], bits)
            expected = _paged_expected(qr, kr, vr, [count], [stop], [0], source_dtype, block_keys, False)
            results.append(record(f"vllm_reserved_{stage}", bits, out[:count].view(count, heads, dim), expected,
                                  {"queries": count, "keys": stop, "page_copy": stage == "decode"}))
            modes, argument = (prefill_modes, "prefill_mode") if stage == "prefill" else (decode_modes, "decode_mode")
            if modes:
                baseline = out.clone()
                for mode in modes:
                    forward_reserved_paged(query, key[first:stop], value[first:stop], storage, block_table,
                                           lengths, offsets, slots[first:stop], out, num_actual_tokens=count,
                                           max_query_len=count, max_seq_len=stop, scale=dim ** -0.5, bits=bits,
                                           **{argument: mode})
                    torch.testing.assert_close(out[count:], torch.zeros_like(out[count:]))
                    results.append(record(f"vllm_reserved_{stage}_{mode}", bits, out[:count].view(count, heads, dim),
                                          expected, {"queries": count, "keys": stop, argument: mode,
                                                     "relative_l2_vs_direct": relative_l2(out, baseline)}))

        for mode in graph_modes:
            decode_q, decode_k, decode_v = q_decode.clone(), key[first:stop].clone(), value[first:stop].clone()
            decode_slots = slots[first:stop].clone()
            decode_args = (decode_q, decode_k, decode_v, storage, block_table, lengths, offsets, decode_slots, out)
            bounds = {"num_actual_tokens": 1, "max_query_len": 1, "max_seq_len": keys,
                      "scale": dim ** -0.5, "bits": bits, "prefill_mode": "staged", "decode_mode": mode}
            stage = f"device={device} bits={bits} mode={mode}"
            print(f"FLAGOS_VERIFY_GRAPH {stage} phase=warmup", flush=True)
            lengths.fill_(stop)
            forward_reserved_paged(*decode_args, **bounds)
            runtime.synchronize()
            print(f"FLAGOS_VERIFY_GRAPH {stage} phase=capture", flush=True)
            graph = graph_class()
            with runtime.graph(graph):
                forward_reserved_paged(*decode_args, **bounds)
            decode_q.copy_(q_next)
            decode_k.copy_(key[stop:keys])
            decode_v.copy_(value[stop:keys])
            decode_slots.copy_(slots[stop:keys])
            lengths.fill_(keys)
            page, offset = decode_slots // page_size, decode_slots % page_size
            for cache in (k_cache, v_cache):
                cache.codes[page, offset] = 0
                cache.scales[page, offset] = -1.0
            print(f"FLAGOS_VERIFY_GRAPH {stage} phase=replay", flush=True)
            graph.replay()
            runtime.synchronize()
            for cache, reference in ((k_cache, kr), (v_cache, vr)):
                torch.testing.assert_close(cache.codes[page, offset], reference.codes[stop:keys])
                torch.testing.assert_close(cache.scales[page, offset], reference.scales[stop:keys])
            expect = _paged_expected(quantize_rows(q_next, bits), kr, vr, [1], [keys], [0], source_dtype, block_keys, False)
            name = "vllm_reserved_decode_graph_replay"
            if mode != "direct":
                name = f"{name}_{mode}"
            results.append(record(name, bits, out.view(1, heads, dim), expect,
                                  {"queries": 1, "keys": keys, "updates_cache": True, "decode_mode": mode}))

            print(f"FLAGOS_VERIFY_GRAPH {stage} phase=replay_padding", flush=True)
            decode_slots.fill_(-1)
            lengths.zero_()
            out.fill_(123)
            graph.replay()
            runtime.synchronize()
            empty = torch.zeros_like(out)
            torch.testing.assert_close(out, empty, rtol=0, atol=0)
            results.append(record(f"{name}_padding", bits, out, empty,
                                  {"queries": 1, "keys": 0, "updates_cache": False, "decode_mode": mode}))
            if graph_replay:
                results.append(verify_static_decode_graph(device, rng, source_dtype, runtime, graph_class, bits, mode))
    return results


def verify_references():
    codes = torch.tensor([[0x78, 0x0F]], dtype=torch.uint8)
    packed = QuantizedRows(codes, torch.tensor([math.log(2)]), 3, 4)
    torch.testing.assert_close(unpack_rows(packed), torch.tensor([[-8, 7, -1]], dtype=torch.int8))
    logits = QuantizedRows(torch.tensor([[3, 1, 2, -128]], dtype=torch.int8), torch.tensor([math.log(2)]), 4, 8)
    lengths = torch.tensor([3], dtype=torch.int32)
    torch.testing.assert_close(log2_softmax_reference(logits, lengths=lengths), torch.tensor([[4/7, 1/7, 2/7, 0.0]]))
    torch.testing.assert_close(log2_softmax_reference(logits, lengths=torch.tensor([0], dtype=torch.int32)),
                               torch.zeros((1, 4)))
    torch.testing.assert_close(log2_softmax_reference(logits, lengths=lengths, nr64=True),
                               torch.tensor([[146, 36, 73, 0]]) / 255.0)
    torch.testing.assert_close(log2_softmax_reference(logits, lengths=torch.tensor([1], dtype=torch.int32), nr64=True),
                               torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    q = quantize_rows(torch.zeros((1, 1, 1, 16)))
    k = quantize_rows(torch.zeros((1, 1, 32, 16)))
    v = quantize_rows(torch.full((1, 1, 32, 16), 2.0))
    torch.testing.assert_close(attention_reference(q, k, v, causal=True, pv_int8=True),
                               torch.full((1, 1, 1, 16), 2.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--operator", choices=("all", "attention", "softmax", "paged", "vllm-bridge"), default="all")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--long-prefill", action="store_true")
    parser.add_argument("--output-dtype", choices=("float16", "bfloat16", "float32"), default="float32")
    parser.add_argument("--block-queries", choices=(16, 32, 64, 128), type=int, default=32)
    parser.add_argument("--block-keys", choices=(32, 64, 128), type=int, default=64)
    parser.add_argument("--prefill-mode", choices=("direct", "reused", "staged"),
                        help="check the selected mode for the vLLM bridge")
    parser.add_argument("--decode-mode", choices=("direct", "split512"),
                        help="check the selected decode mode for the vLLM bridge")
    parser.add_argument("--graph-replay", action="store_true", help="also capture and replay the device graph")
    parser.add_argument("--log2-tiled", action="store_true", help="also verify the 2K-tiled long-row log2 Softmax")
    parser.add_argument("--nr64", action="store_true", help="also verify legacy log2 Softmax with the NR64 reciprocal")
    parser.add_argument("--compiler-evidence", type=Path, help="save compiler artifacts and lowering times as JSON")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.graph_replay and (args.operator not in ("all", "vllm-bridge")
                              or not args.device.startswith(("npu", "cuda")) or args.reference_only):
        parser.error("--graph-replay requires a CUDA or NPU vLLM-bridge run")
    if (args.log2_tiled or args.nr64) and (args.operator not in ("all", "softmax") or args.reference_only):
        parser.error("--log2-tiled and --nr64 require a Softmax run")
    if args.compiler_evidence and args.output and args.compiler_evidence.resolve() == args.output.resolve():
        parser.error("use different paths for correctness results and compiler evidence")
    verify_references()
    print("PyTorch reference invariants verified", flush=True)
    if args.reference_only:
        return
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    rng = torch.Generator().manual_seed(20261128)
    dtype = getattr(torch, args.output_dtype)
    results = []
    with record_compilation(args.compiler_evidence) if args.compiler_evidence else nullcontext():
        if args.operator in ("all", "softmax"):
            results += verify_softmax(args.device, rng, dtype, args.log2_tiled, args.nr64)
        if args.operator in ("all", "attention"):
            results += verify_attention(args.device, rng, dtype, args.long_prefill, args.block_queries, args.block_keys)
        if args.operator in ("all", "paged"):
            results += verify_paged(args.device, rng, dtype, args.long_prefill, args.block_queries, args.block_keys)
        if args.operator in ("all", "vllm-bridge"):
            results += verify_vllm_bridge(args.device, rng, dtype, args.prefill_mode, args.decode_mode, args.graph_replay)
    if args.output:
        args.output.write_text(json.dumps({"device": args.device, "output_dtype": args.output_dtype,
                                           "block_queries": args.block_queries, "block_keys": args.block_keys,
                                           "results": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
