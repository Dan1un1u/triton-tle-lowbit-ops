"""Time the same W8A8 recipe with two independently captured Decode graphs."""

import argparse
import json
import os
from pathlib import Path
import statistics

from bw1000_official_aiter_graph import METRICS, load_workload, publish, sample_request


WORKERS = {
    "frozen": "bw1000_scope_toggle_worker",
    "packed_k": "bw1000_decode_load_worker",
}


def main():
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(WORKERS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    authority = Path("/frozen/baseline")
    baseline = json.loads((authority / "w8a8.json").read_text())
    prompt, output = load_workload(authority / "trajectory.json")
    recipe = json.loads(args.recipe.read_text())
    module = WORKERS[args.mode]
    options = dict(baseline["options"], worker_cls=module + ".Worker", worker_extension_cls=module + ".Audit")
    report = {"mode": args.mode, "options": options, "recipe": recipe, "complete": False,
              "input_sha256": baseline["input_sha256"], "output_sha256": baseline["output_sha256"],
              "samples": []}
    publish(args.out, report)
    engine = LLM(**options)
    cfg = engine.llm_engine.vllm_config
    if cfg.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY" or cfg.cache_config.num_gpu_blocks != 520:
        raise RuntimeError("The model must use the frozen graph and KV settings")
    report["graph_mode"] = cfg.compilation_config.cudagraph_mode.name
    report["kv_pages"] = cfg.cache_config.num_gpu_blocks
    report["audit"], = engine.collective_rpc("install_native_audit", timeout=90, args=(output,))
    assert report["audit"]["visible_devices"] == 1 and report["audit"]["pci_bus_id"] == int(os.environ.get("BW1000_EXPECTED_PCI_BUS", "245"))
    report["captured"], = engine.collective_rpc("portable_capture", timeout=90)
    assert report["captured"]["matrix_key_decode"] == 48 and report["captured"]["matrix_value_decode"] == 48
    assert engine.collective_rpc("configure_prefill_recipe", timeout=60, args=(recipe,)) == [recipe]
    assert engine.collective_rpc("set_profiling_wrappers", timeout=60, args=(False,))[0]["enabled"] is False
    sampler = SamplingParams(temperature=0.0, max_tokens=len(output), min_tokens=len(output), ignore_eos=True)
    report["warmup"] = [sample_request(engine, prompt, sampler, -i - 1) for i in range(2)]
    for i in range(args.rounds):
        row = sample_request(engine, prompt, sampler, i)
        report["samples"].append(row)
        print("BW1000_LOAD_AB", args.mode, i, {k: row[k] for k in METRICS}, flush=True)
        publish(args.out, report)
    report["median"] = {k: statistics.median(x[k] for x in report["samples"]) for k in METRICS}
    report["complete"] = True
    publish(args.out, report)


if __name__ == "__main__":
    main()
