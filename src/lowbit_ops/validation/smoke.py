"""Run one small W8A8 numerical check for each public operator in an installed wheel."""
import argparse
from contextlib import ExitStack
import importlib
import json

from unittest.mock import patch

import torch

from lowbit_ops.quantization.tensors import QuantizedRows, quantize_rows
from lowbit_ops.validation.reference import relative_l2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("npu", "cuda", "musa"))
    parser.add_argument("--verify-family", action="store_true",
                        help="Exercise the five family kernels and verify that their launchers ran.")
    args = parser.parse_args()
    if args.device in ("musa", "npu"):
        importlib.import_module("torch_" + args.device)
    from lowbit_ops.families import family_kernels

    device = torch.device(args.device)
    launches = {}
    with ExitStack() as stack:
        if args.verify_family:
            for op, name in (("gemm", "_scaled_gemm"), ("rmsnorm", "_rmsnorm"), ("swiglu", "_swiglu_int8"),
                             ("attention", "_attention"), ("softmax", "_softmax")):
                module = family_kernels(f"lowbit_ops.ops.{op}", device)
                kernel = getattr(module, name)
                launch = stack.enter_context(patch.object(kernel, "run", wraps=kernel.run))
                launches[f"{module.__name__}.{name}"] = (launch, kernel.fn.__module__)
        check_operators(device, portable=args.verify_family)
    for name, (launch, source) in launches.items():
        if not launch.called:
            raise AssertionError(f"No dispatch to {name}")
        print(json.dumps({"kernel": name, "implementation_module": source, "launches": launch.call_count}), flush=True)


def check_operators(device, *, portable):
    from lowbit_ops.ops.attention import low_bit_attention, low_bit_paged_attention
    from lowbit_ops.ops.attention.reference import attention_reference
    from lowbit_ops.ops.softmax import low_bit_softmax
    from lowbit_ops.ops.softmax.reference import softmax_reference
    from lowbit_ops.validation.verify_linear import check_rmsnorm, check_swiglu, check_w8a8

    rng = torch.Generator().manual_seed(20261209)
    check_w8a8(device, rng)
    check_rmsnorm(device, rng)
    check_swiglu(device, rng, implementation="portable" if portable else "auto")

    def transfer(rows):
        return QuantizedRows(rows.codes.to(device), rows.scales.to(device), rows.width, rows.bits)

    def check(name, actual, expected):
        error = relative_l2(actual.cpu(), expected)
        print(json.dumps({"operator": name, "relative_l2": error}), flush=True)
        if not error < 0.01:
            raise AssertionError(f"{name}: {error}")

    logits = quantize_rows(torch.randn((5, 257), generator=rng), 8)
    check("softmax", low_bit_softmax(transfer(logits)), softmax_reference(logits, output_dtype=torch.float16))
    q, k, v = [quantize_rows(torch.randn(shape, generator=rng), 8)
               for shape in ((1, 4, 31, 64), (1, 2, 128, 64), (1, 2, 128, 64))]
    options = dict(causal=True, pv_int8=False, output_dtype=torch.float16)
    expected = attention_reference(q, k, v, **options)
    check("attention", low_bit_attention(*map(transfer, (q, k, v)), **options), expected)
    if portable:
        # Reverse two physical pages. The table must reconstruct the same causal sequence.
        def token_major(rows, *, pages=False):
            def pack(tensor):
                tokens = tensor[0].transpose(0, 1).contiguous()
                return tokens.unflatten(0, (2, 64)).flip(0) if pages else tokens

            return transfer(QuantizedRows(pack(rows.codes), pack(rows.scales), rows.width, rows.bits))

        actual = low_bit_paged_attention(
            token_major(q), token_major(k, pages=True), token_major(v, pages=True),
            torch.tensor([[1, 0]], dtype=torch.int32, device=device),
            torch.tensor([128], dtype=torch.int32, device=device),
            torch.tensor([0, 31], dtype=torch.int32, device=device),
            max_query_len=31, max_seq_len=128, use_tuned_tile=False, **options,
        )
        check("paged_attention", actual.transpose(0, 1).unsqueeze(0), expected)


if __name__ == "__main__":
    main()
