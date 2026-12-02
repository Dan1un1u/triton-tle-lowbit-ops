"""Measure one reproducible 32K/128 Qwen3 request on a local vLLM server."""

import argparse
import hashlib
import http.client
import json
import random
import statistics
import time
from contextlib import closing
from pathlib import Path

from .bench_e2e import MODEL_ALIAS


INPUT_TOKENS = 32768
OUTPUT_TOKENS = 128
SEED = 20261127
METRICS = (
    "prefill_ttft_ms",
    "decode_ms",
    "request_ms",
    "decode_ms_per_token",
    "stream_done_ms",
)


def prompt_ids(path):
    if path is None:
        rng = random.Random(SEED)
        # These IDs are ordinary tokens in the Qwen3 tokenizer.
        return [rng.randrange(1024, 32768) for _ in range(INPUT_TOKENS)]
    ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or len(ids) != INPUT_TOKENS or any(
        type(token) is not int or not 0 <= token < 151936 for token in ids
    ):
        raise ValueError(f"expected {INPUT_TOKENS} valid Qwen3 token IDs in {path}")
    return ids


def profile_action(port, timeout, endpoint):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        connection.request("POST", endpoint, body=b"")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{endpoint} HTTP {response.status}: {response.read(500)!r}")
        response.read()


def measure(port, timeout, body, expected_prompt):
    usage = None
    emitted = []
    first = last = done = None
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        started = time.perf_counter_ns()
        connection.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"completion HTTP {response.status}: {response.read(500)!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            arrived = time.perf_counter_ns()
            data = line[5:].strip()
            if data == b"[DONE]":
                done = arrived
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"stream error: {event['error']}")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                accepted = choice.get("prompt_token_ids")
                if accepted is not None and accepted != expected_prompt:
                    raise RuntimeError("the server returned a different input token sequence")
                tokens = choice.get("token_ids")
                if tokens:
                    if first is None:
                        first = arrived
                    last = arrived
                    emitted.extend(tokens)

    if done is None or first is None or last is None or usage is None:
        raise RuntimeError("incomplete completion stream or missing token IDs and usage")
    counts = usage["prompt_tokens"], usage["completion_tokens"], len(emitted)
    if counts != (INPUT_TOKENS, OUTPUT_TOKENS, OUTPUT_TOKENS):
        raise RuntimeError(f"unexpected prompt/output/reported token counts: {counts}")
    return {
        "prefill_ttft_ms": (first - started) / 1e6,
        "decode_ms": (last - first) / 1e6,
        "request_ms": (last - started) / 1e6,
        "decode_ms_per_token": (last - first) / ((OUTPUT_TOKENS - 1) * 1e6),
        "stream_done_ms": (done - started) / 1e6,
        "output_ids": emitted,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default=MODEL_ALIAS)
    parser.add_argument("--input-ids", type=Path, help="JSON array of exactly 32768 input token IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--profile", action="store_true", help="capture a diagnostic trace with vLLM's profiler")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.timeout < 1:
        parser.error("repeats and timeout must be positive, and warmup must be nonnegative")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    ids = prompt_ids(args.input_ids)
    body = json.dumps(
        {"model": args.model, "prompt": ids, "stream": True, "stream_options": {"include_usage": True},
         "max_tokens": OUTPUT_TOKENS, "min_tokens": OUTPUT_TOKENS, "ignore_eos": True, "temperature": 0,
         "seed": SEED, "return_token_ids": True},
        separators=(",", ":"),
    ).encode()
    for _ in range(args.warmup):
        measure(args.port, args.timeout, body, ids)

    if args.profile:
        profile_action(args.port, args.timeout, "/start_profile")
    try:
        samples = [measure(args.port, args.timeout, body, ids) for _ in range(args.repeats)]
    finally:
        if args.profile:
            profile_action(args.port, args.timeout, "/stop_profile")

    report = {
        "model": args.model,
        "concurrency": 1,
        "input_tokens": INPUT_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "input_ids": ids,
        "request_sha256": hashlib.sha256(body).hexdigest(),
        "profile_enabled": args.profile,
        "warmup_requests": args.warmup,
        "samples": samples,
        "median": {key: statistics.median(sample[key] for sample in samples) for key in METRICS},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps(report["median"]), flush=True)


if __name__ == "__main__":
    main()
