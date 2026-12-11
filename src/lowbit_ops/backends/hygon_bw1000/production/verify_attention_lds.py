"""Check the isolated BW1000 P-to-PV layout kernel on full real BF16 outputs."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import re

import torch
import triton

from lowbit_ops.ops.attention import low_bit_paged_attention
from lowbit_ops.backends.hygon_bw1000.production.attention_lds_probe import patched
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.attention.cache import allocate_paged_kv, quantize_token_heads, write_paged_kv
from lowbit_ops.validation.reference import attention_reference
from lowbit_ops.quantization.tensors import quantize_rows


ATTENTION = import_module("lowbit_ops.ops.attention.gpu")
ARGUMENTS = (
    "q_ptr", "k_ptr", "v_ptr", "qs_ptr", "ks_ptr", "vs_ptr", "output_ptr",
    "max_ptr", "sum_ptr", "tables_ptr", "lengths_ptr", "offsets_ptr", "value_sums_ptr",
)


class LdsKernel:
    def __init__(self, base, arm, directory):
        self.base = base
        self.arm = arm
        self.directory = directory
        self.cache = {}

    def __getitem__(self, grid):
        def run(*args, **options):
            pointers, constants = args[:len(ARGUMENTS)], args[len(ARGUMENTS):]
            options = dict(options, kpack=2)
            if self.arm is None:
                return self.base[grid](*args, **options)
            if any(ptr.data_ptr() % 16 for ptr in pointers):
                raise RuntimeError("The staged MMAC replay expects 16-byte aligned operands")
            key = grid, tuple(ptr.dtype for ptr in pointers), constants, tuple(sorted(options.items()))
            if key not in self.cache:
                generic = self.base.warmup(*args, grid=grid, **options)
                text = generic.asm["ttgir"]
                signature = next(line for line in text.splitlines() if "tt.func public @_attention(" in line)
                pointer_names = tuple(re.findall(r"%([a-z_]+): !tt\.ptr<", signature))
                if pointer_names != ARGUMENTS:
                    raise RuntimeError(f"Unexpected TTGIR argument order {pointer_names}")
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / f"{generic.hash}-{self.arm}.ttgir"
                path.write_text(patched(text, self.arm))
                kernel = triton.compile(str(path), target=generic.metadata.target, options=options)
                if len(kernel.src.signature) != len(ARGUMENTS):
                    raise RuntimeError("The compiled IR did not preserve the staged Attention launcher ABI")
                assembly = kernel.asm["amdgcn"]
                if "v_mmac_i32_16x16x32_i8" not in assembly or "v_mmac_f32_16x16x16_f16" not in assembly:
                    raise RuntimeError("The staged Attention binary is missing the contracted MMAC instructions")
                self.cache[key] = kernel[grid]
                print("BW1000_LDS_BINARY", self.arm, kernel.hash, kernel.n_regs, flush=True)
            self.cache[key](*pointers)

        return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", default="direct-p")
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    torch.set_float32_matmul_precision("highest")
    saved = torch.load(args.replay, map_location="cpu", weights_only=True)
    q, k, v = (x.to(DEVICE, dtype=torch.bfloat16) for x in saved["qkv"])
    queries, heads, width = q.shape
    keys, kv_heads, _ = k.shape
    assert (queries, keys, heads, kv_heads, width) == (8192, 32768, 32, 4, 128)
    report = {}
    for tokens in (8192, 16384, 24576, 32768):
        ends = torch.tensor([0, queries], dtype=torch.int32, device=DEVICE)
        lengths = torch.tensor([tokens], dtype=torch.int32, device=DEVICE)
        page_size = 64
        num_pages = tokens // page_size
        history = tokens - queries
        pages = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32, device=DEVICE)[None, :]
        slots = (pages.T * page_size + torch.arange(page_size, device=DEVICE, dtype=torch.int32)).reshape(-1).long()
        pc, pv = allocate_paged_kv(num_pages, page_size, kv_heads, width, width, bits=8, device=DEVICE)
        write_paged_kv(k[:history], v[:history], slots[:history], pc, pv)
        baseline, candidate = torch.empty_like(q), torch.empty_like(q)
        scratch = args.out.parent / "attention-layout-ir"
        prepared = {None: LdsKernel(ATTENTION._attention, None, scratch),
                    args.arm: LdsKernel(ATTENTION._attention, args.arm, scratch)}

        def replay(arm, out):
            original = ATTENTION._attention
            ATTENTION._attention = prepared[arm]
            try:
                write_paged_kv(k[history:tokens], v[history:tokens], slots[history:], pc, pv)
                return low_bit_paged_attention(
                    quantize_token_heads(q), pc, pv, pages, lengths, ends,
                    max_query_len=queries, max_seq_len=tokens, out=out, output_dtype=q.dtype,
                    pv_int8=False, use_tuned_tile=False, prefill_layout="staged", num_warps=4,
                    block_queries=128 if tokens == keys else 64, block_keys=64,
                    num_stages=1, query_head_group=8,
                )
            finally:
                ATTENTION._attention = original

        timing, out = paired({"control": lambda: replay(None, baseline),
                              "candidate": lambda: replay(args.arm, candidate)}, burst=2, rounds=7)
        actual = out["candidate"]
        if not torch.equal(actual, out["control"]):
            raise RuntimeError(f"New LDS layout changed the BF16 output at {tokens} tokens")

        # The full independent reference is needed at the principal 32K acceptance point.
        l2 = None
        if tokens == keys:
            qq, kk, vv = (quantize_rows(x.transpose(0, 1).unsqueeze(0).contiguous()) for x in (q, k, v))
            expected = attention_reference(
                qq, kk, vv, causal=True, query_start=history, block_keys=64,
                fp16_pv_operands=True, pv_int8=False, dequantize_value=True,
                output_dtype=q.dtype, row_chunk=64,
            ).squeeze(0).transpose(0, 1)
            l2 = validate("full 32K attention", actual, expected)
        result = dict(timing, arm=args.arm, bitwise_control=True, full_l2=l2,
                      elements=actual.numel(), capture_input_layer=saved.get("layer"))
        report[tokens] = result
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print("BW1000_LDS_VERIFY", tokens, json.dumps({k:v for k,v in result.items() if k != "samples_us"}), flush=True)


if __name__ == "__main__":
    main()
