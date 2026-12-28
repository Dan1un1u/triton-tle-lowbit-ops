"""Device timeline for one current frozen request on the P800."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from p800_portable_progress import CHUNK, INPUT_HASH, INPUT_TOKENS, METRICS
from p800_portable_progress import OUTPUT_HASH, OUTPUT_TOKENS, PAGE
from p800_portable_progress import load_workload, publish, sample_request


def rpc(engine, method, *args):
    return engine.collective_rpc(method, timeout=120, args=args)


def main():
    from vllm import LLM, SamplingParams, __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=("bf16", "w8a8", "portable"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    prompt, fixed = load_workload(args.trajectory)
    metadata = json.loads((args.model/"config.json").read_text())
    quant = (metadata.get("quantization_config") or {}).get("quant_method")
    assert quant == (None if args.arm == "bf16" else "compressed-tensors")
    portable = args.arm == "portable"
    worker = "PortableTimelineWorker" if portable else "OfficialTimelineWorker"
    options = dict(model=str(args.model), tokenizer=str(args.tokenizer), dtype="bfloat16",
                   tensor_parallel_size=1, enforce_eager=False, trust_remote_code=False,
                   max_model_len=INPUT_TOKENS+OUTPUT_TOKENS, max_num_batched_tokens=CHUNK,
                   max_num_seqs=1, block_size=PAGE, enable_chunked_prefill=True,
                   enable_prefix_caching=False, gpu_memory_utilization=.88,
                   num_gpu_blocks_override=260, disable_log_stats=False,
                   async_scheduling=False,
                   compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                                           cudagraph_capture_sizes=[1]),
                   worker_extension_cls=("portable_timeline_worker." if portable else "timeline_worker.")+worker)
    if portable:
        options["worker_cls"] = "p800_chunk_profile_worker.PackedDecodeWorker"
    if quant:
        options["quantization"] = quant
    engine = LLM(**options)
    mode = engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert mode == "FULL_DECODE_ONLY", mode
    natural = os.environ.get("P800_HOLDOUT") == "1"
    # The natural route cannot force a token: the replacement queue is empty.
    (native,) = rpc(engine, "install_native_audit", [] if natural else fixed)
    assert rpc(engine, "install_timeline", args.arm) == [0]
    dtype = native["dense_probe"]["parameters"]["weight"]
    assert dtype == ("torch.bfloat16" if args.arm == "bf16" else "torch.int8"), native
    if portable:
        assert rpc(engine, "set_p800_page_pack", True) == [0]
        for method,value in (("set_merge_compare_arm","candidate"),
                             ("set_raw_prefill_mode","both"),
                             ("set_p800_query_fold",False),
                             ("set_p800_head_norm",True),
                             ("set_p800_moe_combine",True),
                             ("set_p800_row_repair",True)):
            assert rpc(engine, method, value) == [0]
    sampler = SamplingParams(temperature=0., max_tokens=OUTPUT_TOKENS,
                             min_tokens=0 if natural else OUTPUT_TOKENS, ignore_eos=True)
    report = dict(arm=args.arm, vllm=__version__, options=options, effective_graph_mode=mode,
                  input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS, input_sha256=INPUT_HASH,
                  output_sha256=OUTPUT_HASH, device_uuid=os.environ.get("P800_VERIFIED_UUID"),
                  native_dispatch=native, warmup=[], samples=[],
                  completed=False)
    if natural:
        from holdout_runner import evaluate

        def ask(p, index):
            assert rpc(engine, "prepare_timeline", False) == [0]
            row = sample_request(engine, p, sampler, index)
            (events,) = rpc(engine, "read_timeline")
            assert len(events) == 131
            return row

        return evaluate(engine, args, rpc, report, prompt, ask)

    for group,rounds in (("warmup",args.warmup),("samples",args.repeats)):
        for index in range(rounds):
            assert rpc(engine, "prepare_timeline", group=="profile") == [0]
            sample = sample_request(engine, prompt, sampler, index)
            (events,) = rpc(engine, "read_timeline")
            sample["phase_event_ms"] = events[:4]+[["D",127,sum(e[2] for e in events[4:])]]
            if portable:
                dispatch = sample["audit"]["portable_prefill_dispatch"]
                assert dispatch["prefill_key384_tile_bound"] == 96 and dispatch["prefill_native_int8_qk"] == 192
            if group == "profile":
                report["profile"] = sample
            else:
                report[group].append(sample)
            print("TIMELINE_SAMPLE", args.arm, group, index, sample["wall_s"],
                  sample["phase_event_ms"], flush=True)
            publish(args.output, report)
    report["median"] = {key:median(row[key] for row in report["samples"]) for key in METRICS}
    report["completed"] = True
    publish(args.output,report)


if __name__ == "__main__":
    main()
