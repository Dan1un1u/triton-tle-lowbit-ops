"""Check the unchanged shared kernels on the S5000 before wiring their vLLM entries."""

import argparse
import json
from pathlib import Path
import traceback

import torchada
import torch

from quant_attention.attention import low_bit_paged_attention
from quant_attention.cache import allocate_paged_kv, quantize_token_heads, write_paged_kv
from quant_attention.reference import attention_reference
from quant_attention.tensors import quantize_rows
from qwen3_int8.int8_gemm import indexed_expert_int8_gemm
from qwen3_int8.validate_t150_portable import check, check_elementwise, check_gemm


def check_indexed_experts(rng):
    device = torch.device("musa", 0)
    ids = torch.tensor([8, 2, 6, 0, 5, 3, 7, 1], dtype=torch.int32)
    device_ids = ids.to(device)
    results = {}
    for rows, n, k in ((1, 1536, 2048), (8, 2048, 768)):
        activation = torch.randint(-127, 128, (rows, k), generator=rng, dtype=torch.int8)
        weight = torch.randint(-127, 128, (9, n, k), generator=rng, dtype=torch.int8)
        row_scale = torch.rand(rows, generator=rng) * 0.01 + 0.001
        channel_scale = torch.rand((9, n), generator=rng) * 0.01 + 0.001
        expected = torch.stack([
            (activation[0 if rows == 1 else route][None].int() @ weight[expert].T.int())[0].float()
            * row_scale[0 if rows == 1 else route] * channel_scale[expert]
            for route, expert in enumerate(ids.tolist())
        ]).bfloat16()
        operands = [tensor.to(device) for tensor in (activation, weight, row_scale, channel_scale)]

        def call():
            return indexed_expert_int8_gemm(*operands, device_ids, output_dtype=torch.bfloat16)

        result = call()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            replayed = call()
        graph.replay()
        torch.musa.synchronize()
        torch.testing.assert_close(replayed, result, atol=0, rtol=0)
        results[f"{rows}_{n}_{k}"] = {"relative_l2": check(result, expected), "graph_replay": True}
    return results


def check_paged_attention(rng):
    device = torch.device("musa", 0)
    pages, page_size, kv_heads, width = 6, 128, 4, 128
    context = 512
    table = torch.tensor([[5, 2, 4, 1]], dtype=torch.int32, device=device)
    slots = (table.T * page_size + torch.arange(page_size, device=device)).flatten().int()
    key, value = [torch.randn((context, kv_heads, width), generator=rng).bfloat16() for _ in range(2)]
    k_cache, v_cache = allocate_paged_kv(pages, page_size, kv_heads, width, width, bits=8, device=device)
    write_paged_kv(key.to(device), value.to(device), slots, k_cache, v_cache)
    k_reference, v_reference = [quantize_rows(x.transpose(0, 1)[None]) for x in (key, value)]
    lengths = torch.tensor([context], dtype=torch.int32, device=device)
    results = {}
    for count in (17, 1):
        query = torch.randn((count, 32, width), generator=rng).bfloat16()
        q = quantize_token_heads(query.to(device))
        q_reference = quantize_rows(query.transpose(0, 1)[None])
        expected = attention_reference(
            q_reference, k_reference, v_reference, causal=True, query_start=context - count,
            pv_int8=False, output_dtype=torch.bfloat16,
        )[0].transpose(0, 1).contiguous()
        offsets = torch.tensor([0, count], dtype=torch.int32, device=device)

        def call():
            return low_bit_paged_attention(
                q, k_cache, v_cache, table, lengths, offsets,
                max_query_len=count, max_seq_len=context, block_queries=32, block_keys=64,
                pv_int8=False, output_dtype=torch.bfloat16,
            )

        output = call()
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            replayed = call()
        graph.replay()
        torch.musa.synchronize()
        torch.testing.assert_close(output, replayed, atol=0, rtol=0)
        results[str(count)] = {"relative_l2": check(output, expected), "graph_replay": True}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.musa.set_device(0)
    torch.set_num_threads(4)
    result = {"gpu": torch.musa.get_device_name(0), "tests": {}}
    for name, verify in (("gemm", check_gemm), ("elementwise", check_elementwise), ("attention", check_paged_attention),
                         ("indexed_experts", check_indexed_experts)):
        try:
            result["tests"][name] = {"passed": True, "checks": verify(torch.Generator().manual_seed(20261203))}
        except Exception as exc:
            traceback.print_exc()
            result["tests"][name] = {"passed": False, "error": str(exc)}
        print("S5000_SHARED_CHECK", name, json.dumps(result["tests"][name]), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not all(test["passed"] for test in result["tests"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
