"""Check the TianGai portable operator paths against independent PyTorch arithmetic."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from portable.rmsnorm import rmsnorm_bf16
from portable.swiglu import swiglu_int8
from quant_attention.attention import low_bit_paged_attention
from quant_attention.cache import quantize_token_heads, view_reserved_kv_page, write_paged_kv
from quant_attention.reference import attention_reference, relative_l2, softmax_reference
from quant_attention.softmax import low_bit_softmax
from quant_attention.tensors import QuantizedRows, dequantize_rows, quantize_rows
from qwen3_int8.bench_gemm import latency_samples
from qwen3_int8.int8_gemm import expert_row_tiles, grouped_int8_gemm, scaled_int8_gemm


def check(actual, expected):
    error = relative_l2(actual.cpu(), expected)
    if not error < 0.01:
        raise AssertionError(f"relative L2 {error:.6g} is not below 1%")
    return error


def check_elementwise(rng):
    x = torch.randn((65, 2048), generator=rng).bfloat16()
    residual = torch.randn(x.shape, generator=rng).bfloat16()
    residual[0] = -x[0]
    gamma = torch.randn((2048,), generator=rng).bfloat16()
    total = x.float() + residual.float()
    unit = (total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    expected = (unit.float() * gamma.float()).bfloat16()
    result, next_residual, (codes, scales) = rmsnorm_bf16(
        x.cuda(), gamma.cuda(), 1e-6, residual=residual.cuda(), quantize=True,
    )
    torch.testing.assert_close(next_residual.cpu(), total.bfloat16(), rtol=0, atol=0)
    checks = {"rmsnorm_bf16": check(result, expected),
              "rmsnorm_int8": check(codes.float() * scales[:, None], dequantize_rows(quantize_rows(expected)))}
    packed = torch.randn((65, 768), generator=rng).bfloat16()
    packed[0].zero_()
    gate, value = packed.float().chunk(2, -1)
    expected = (torch.nn.functional.silu(gate) * value).bfloat16()
    codes, scales = swiglu_int8(packed.cuda())
    checks["swiglu_int8"] = check(codes.float() * scales[:, None], dequantize_rows(quantize_rows(expected)))
    logits = torch.randn((5, 32768), generator=rng)
    for bits in (4, 8):
        rows = quantize_rows(logits, bits)
        gpu = QuantizedRows(rows.codes.cuda(), rows.scales.cuda(), rows.width, rows.bits)
        checks[f"softmax_int{bits}"] = check(low_bit_softmax(gpu), softmax_reference(rows, output_dtype=torch.float16))
    return checks


def check_gemm(rng):
    out = {}
    for m, k, n in ((1, 2048, 2560), (65, 2048, 2560), (65, 384, 2048)):
        a = torch.randint(-127, 128, (m, k), generator=rng, dtype=torch.int8)
        w = torch.randint(-127, 128, (n, k), generator=rng, dtype=torch.int8)
        row = torch.rand((m,), generator=rng) / 127
        channel = torch.rand((n,), generator=rng) / 127
        expected = ((a.int() @ w.int().T).float() * row[:, None] * channel).bfloat16()
        result = scaled_int8_gemm(a.cuda(), w.cuda(), row.cuda(), channel.cuda(), output_dtype=torch.bfloat16)
        out[f"dense_{m}_{k}_{n}"] = check(result, expected)
    for counts, k, n in (({0: 35, 17: 33, 127: 5}, 2048, 768), ({3: 4, 63: 3, 127: 1}, 384, 2048)):
        m = sum(counts.values())
        a = torch.randint(-127, 128, (m, k), generator=rng, dtype=torch.int8)
        w = torch.randint(-127, 128, (128, k, n), generator=rng, dtype=torch.int8).transpose(1, 2)
        row = torch.rand((m,), generator=rng) / 127
        channel = torch.rand((128, n), generator=rng) / 127
        offsets = torch.tensor([counts.get(i, 0) for i in range(128)], dtype=torch.int32, device="cuda")
        dev = (a.cuda(), w.cuda(), row.cuda(), channel.cuda())

        def invoke():
            return grouped_int8_gemm(*dev, expert_row_tiles(offsets), output_dtype=torch.bfloat16)

        result = invoke()
        if m == 8:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = invoke()
            counts = {0: 1, 17: 5, 80: 2}
            offsets.copy_(torch.tensor([counts.get(i, 0) for i in range(128)], dtype=torch.int32, device="cuda"))
            graph.replay()
        expected = []
        start = 0
        for expert, rows in sorted(counts.items()):
            stop = start + rows
            pair = (a[start:stop].int() @ w[expert].int().T).float()
            expected.append((pair * row[start:stop, None] * channel[expert]).bfloat16())
            start = stop
        out[f"grouped_{m}_{k}_{n}"] = check(result, torch.cat(expected))
    return out


def check_attention(rng, num_queries, tiles, repeats):
    pages, page_size, heads, width, seq = 258, 128, 2, 128, 32768
    table = torch.randperm(pages, generator=rng)[:seq // page_size].to(torch.int32)
    slots = (table[:, None] * page_size + torch.arange(page_size)).flatten()
    q = torch.randn((num_queries, 16, width), generator=rng).bfloat16()
    k, v = [torch.randn((seq, heads, width), generator=rng).bfloat16() for _ in range(2)]
    storage = torch.empty((2, pages, page_size, heads, width), dtype=torch.bfloat16, device="cuda")
    k_cache, v_cache = [view_reserved_kv_page(plane, bits=8) for plane in storage]
    table_gpu, slots_gpu = table[None].cuda(), slots.cuda()
    write_paged_kv(k.cuda(), v.cuda(), slots_gpu, k_cache, v_cache)
    q_gpu = quantize_token_heads(q.cuda())
    lengths = torch.tensor([seq], dtype=torch.int32, device="cuda")
    positions = torch.tensor([0, num_queries], dtype=torch.int32, device="cuda")
    sample = sorted({0, num_queries // 2, num_queries - 1})
    expected = []
    cpu_k = quantize_rows(k.transpose(0, 1)[None])
    cpu_v = quantize_rows(v.transpose(0, 1)[None])
    for point in sample:
        q_sample = quantize_rows(q[point, [0, 8]][None, :, None])
        answer = attention_reference(q_sample, cpu_k, cpu_v, causal=True,
                                     query_start=seq - num_queries + point,
                                     pv_int8=False, output_dtype=torch.bfloat16)
        expected.append(answer[0, :, 0])
    expected = torch.stack(expected)
    results = []
    for block_q, block_k in tiles:
        dest = torch.empty_like(q, device="cuda")

        def invoke():
            return low_bit_paged_attention(
                q_gpu, k_cache, v_cache, table_gpu, lengths, positions, max_query_len=num_queries,
                max_seq_len=seq, block_queries=block_q, block_keys=block_k, pv_int8=False,
                output_dtype=torch.bfloat16, out=dest,
            )

        result = invoke()
        error = check(result[sample][:, [0, 8]], expected)
        record = dict(queries=num_queries, context=seq, block_q=block_q, block_k=block_k, relative_l2=error)
        if repeats:
            record["kernel_us"] = median(latency_samples(invoke, torch.cuda, 2, repeats))
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-only", action="store_true")
    parser.add_argument("--queries", type=int, default=8192)
    parser.add_argument("--tiles", default="32x64")
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("/reports/validation.json"))
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(20261203)
    result = {}
    if not args.attention_only:
        result["gemm"] = check_gemm(rng)
        result["elementwise"] = check_elementwise(rng)
    variants = [tuple(map(int, tile.split("x"))) for tile in args.tiles.split(",")]
    result["paged_attention"] = check_attention(rng, args.queries, variants, args.repeats)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
