"""Reuse the frozen 32K graph recipe and capture all four prefill blocks at three layers."""

import argparse
import json
import os
from pathlib import Path

from bw1000_official_aiter_graph import load_workload, publish, sample_request


def main():
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    anchor = Path("/frozen/baseline")
    baseline = json.loads((anchor / "w8a8.json").read_text())
    prompt, output = load_workload(anchor / "trajectory.json")
    recipe = json.loads(args.recipe.read_text())
    name = "bw1000_real_rms_capture_worker"
    options = dict(baseline["options"], worker_cls=name+".Worker", worker_extension_cls=name+".Audit")
    report = dict(complete=False, input_tokens=len(prompt), output_tokens=len(output), options=options,
                  input_sha256=baseline["input_sha256"], output_sha256=baseline["output_sha256"],
                  performance_claim=False)
    publish(args.out, report)

    engine = LLM(**options)
    cfg = engine.llm_engine.vllm_config
    report["graph_mode"] = cfg.compilation_config.cudagraph_mode.name
    report["kv_pages"] = cfg.cache_config.num_gpu_blocks
    report["max_batched_tokens"] = cfg.scheduler_config.max_num_batched_tokens
    assert (report["graph_mode"], report["kv_pages"], report["max_batched_tokens"]) == (
        "FULL_DECODE_ONLY", 520, 8192)
    report["audit"], = engine.collective_rpc("install_native_audit", timeout=90, args=(output,))
    assert report["audit"]["visible_devices"] == 1 and report["audit"]["pci_bus_id"] == int(os.environ.get("BW1000_EXPECTED_PCI_BUS", "245"))
    report["captured"], = engine.collective_rpc("portable_capture", timeout=90)
    assert report["captured"]["packed_k_decode"] == 48
    assert engine.collective_rpc("configure_prefill_recipe", timeout=60, args=(recipe,)) == [recipe]
    assert engine.collective_rpc("set_profiling_wrappers", timeout=60, args=(False,))[0]["enabled"] is False
    assert engine.collective_rpc("begin_post_attention_capture", timeout=60,
                                 args=(str(args.destination),)) == [[0, 23, 47]]
    publish(args.out, report)
    sampler = SamplingParams(temperature=0.0, max_tokens=len(output), min_tokens=len(output), ignore_eos=True)
    observation = sample_request(engine, prompt, sampler, 0)
    if observation["output_token_sha256"] != report["output_sha256"]:
        raise RuntimeError("Real prefill capture changed the fixed request output")
    report["replay_audit"] = observation["audit"]
    report["fixtures"], = engine.collective_rpc("finish_post_attention_capture", timeout=90)
    assert len(report["fixtures"]) == 12
    report["complete"] = True
    publish(args.out, report)
    print("BW1000_REAL_RMS_READY", len(report["fixtures"]), args.destination, flush=True)


if __name__ == "__main__":
    main()
