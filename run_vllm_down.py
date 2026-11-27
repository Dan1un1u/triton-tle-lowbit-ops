"""Verify or time the single-layer Down replacement with vLLM offline inference."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--mode", required=True, choices=("fp16", "w4a8"))
    p.add_argument("--fixture", type=Path)
    p.add_argument("--trace", type=Path, help="verify prefill and decode dispatch, outside timing")
    p.add_argument("--input-len", type=int, default=32)
    p.add_argument("--output-len", type=int, default=8)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--device-memory-fraction", type=float, default=0.3)
    args = p.parse_args()
    if args.input_len < 2 or args.output_len < 2 or args.repeats < 0:
        p.error("require at least two input and output tokens and nonnegative repeats")
    if args.mode == "w4a8" and args.fixture is None:
        p.error("w4a8 mode requires an HTP Down fixture")
    if args.trace is not None and args.mode != "w4a8":
        p.error("dispatch tracing requires w4a8 mode")
    if args.trace is not None and args.repeats:
        p.error("use --repeats 0 with --trace to keep tracing outside timing")
    if args.fixture is not None:
        os.environ["HTP_W4A8_DOWN_FIXTURE"] = str(args.fixture.resolve(strict=True))
    if args.trace is not None:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        os.environ["HTP_W4A8_DOWN_TRACE"] = str(args.trace.resolve())
    else:
        os.environ.pop("HTP_W4A8_DOWN_TRACE", None)

    from vllm import LLM, SamplingParams

    quantization = "htp_w4a8_down" if args.mode == "w4a8" else None
    context = args.input_len + args.output_len + 32
    llm = LLM(
        model=str(args.model.resolve(strict=True)),
        quantization=quantization,
        dtype="float16",
        tensor_parallel_size=1,
        max_model_len=context,
        max_num_batched_tokens=context,
        max_num_seqs=1,
        gpu_memory_utilization=args.device_memory_fraction,
        kv_cache_memory_bytes=512 * 1024**2,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        disable_log_stats=True,
    )
    prompt = {"prompt_token_ids": [100 + (i * 17) % 5000 for i in range(args.input_len)]}
    sampling = SamplingParams(
        temperature=0, max_tokens=args.output_len, min_tokens=args.output_len,
        ignore_eos=True, detokenize=False,
    )

    def generate():
        tokens = llm.generate([prompt], sampling, use_tqdm=False)[0].outputs[0].token_ids
        if len(tokens) != args.output_len:
            raise RuntimeError(f"expected {args.output_len} output tokens, got {len(tokens)}")

    start_offset = args.trace.stat().st_size if args.trace and args.trace.exists() else 0
    generate()
    if args.trace is not None:
        if not args.trace.is_file():
            raise RuntimeError("vLLM generation did not call the W4A8 Down method")
        with args.trace.open(encoding="utf-8") as stream:
            stream.seek(start_offset)
            calls = [json.loads(line) for line in stream if line.strip()]
        shapes = [call["rows"] for call in calls]
        if args.input_len not in shapes or 1 not in shapes:
            raise RuntimeError(f"expected both prefill and decode W4A8 dispatch, got {shapes}")
        print("VLLM_DISPATCH " + json.dumps({
            "input_tokens": args.input_len, "output_tokens": args.output_len,
            "calls": calls,
        }), flush=True)

    if args.repeats:
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            generate()
            times.append(time.perf_counter() - start)
        median = statistics.median(times)
        print("VLLM_BENCH " + json.dumps({
            "mode": args.mode, "input_tokens": args.input_len, "output_tokens": args.output_len,
            "median_ms": median * 1000, "output_tokens_per_second": args.output_len / median,
            "samples_s": times,
        }), flush=True)


if __name__ == "__main__":
    main()
