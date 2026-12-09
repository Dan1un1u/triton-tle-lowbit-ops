"""Factorial measurement of QKV writeback and idle profiling scope overhead."""

import argparse
import json
from pathlib import Path
import statistics

from bw1000_official_aiter_graph import METRICS, load_workload, publish, sample_request


def main():
    import torch
    import triton
    from vllm import LLM, SamplingParams, __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--control-recipe", type=Path)
    parser.add_argument("--profile-path", type=Path)
    parser.add_argument("--profile-audit-class", default="bw1000_ffn_profile.Audit")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker-module", default="backends.hygon_bw1000.graph_ffn")
    parser.add_argument("--capture-inputs", action="store_true")
    parser.add_argument("--validate-qk-norm", action="store_true")
    parser.add_argument("--validate-gate-pair", action="store_true")
    parser.add_argument("--validate-qkv-panel", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen = Path("/frozen/baseline")
    original = json.loads((frozen / "w8a8.json").read_text())
    prompt, output = load_workload(frozen / "trajectory.json")
    module = args.worker_module
    audit = args.profile_audit_class if args.profile_path else module+".Audit"
    options = dict(original["options"], worker_cls=module+".Worker", worker_extension_cls=audit)
    control = json.loads(args.control_recipe.read_text()) if args.control_recipe is not None else None
    recipe = json.loads(args.recipe.read_text()) if args.recipe is not None else None
    report = {
        **{key: original[key] for key in ("input_tokens", "output_tokens", "input_sha256", "output_sha256")},
        "complete": False, "torch": torch.__version__, "triton": triton.__version__, "vllm": __version__,
        "options": options, "control_recipe": control, "prefill_recipe": recipe, "warmup": [], "samples": {},
    }
    publish(args.out, report)
    engine = LLM(**options)
    config = engine.llm_engine.vllm_config
    report["graph_mode"] = config.compilation_config.cudagraph_mode.name
    report["effective_cache"] = dict(dtype=config.cache_config.cache_dtype,
                                     block_size=config.cache_config.block_size,
                                     num_gpu_blocks=config.cache_config.num_gpu_blocks)
    if report["graph_mode"] != "FULL_DECODE_ONLY" or report["effective_cache"] != original["effective_cache"]:
        raise RuntimeError("Graph mode or KV allocation differs from the frozen BW1000 request")
    report["native_dispatch"], = engine.collective_rpc("install_native_audit", timeout=90, args=(output,))
    native = report["native_dispatch"]
    assert native["visible_devices"] == 1 and native["pci_bus_id"] == 245, native
    report["portable_capture"], = engine.collective_rpc("portable_capture", timeout=90)
    publish(args.out, report)
    print("BW1000_SPECIALIZED_CAPTURE", json.dumps(report["portable_capture"]), flush=True)

    if control is None or recipe is None:
        raise ValueError("Control and closed projection recipes are both required")
    arms = {
        "control_with_wrappers": (control, True),
        "closed_without_wrappers": (recipe, False),
        "control_without_wrappers": (control, False),
        "closed_with_wrappers": (recipe, True),
    }
    sampler = SamplingParams(temperature=0.0, max_tokens=len(output), min_tokens=len(output), ignore_eos=True)

    def sample(name, config, iteration, *, wrappers=True):
        if name != "profiled":
            active, = engine.collective_rpc("set_profiling_wrappers", timeout=60, args=(wrappers,))
            if active["enabled"] != wrappers or active["scopes"] <= 1:
                raise RuntimeError(f"Worker returned an unexpected set of profiling wrappers: {active}")
        accepted, = engine.collective_rpc("configure_prefill_recipe", timeout=60, args=(config,))
        if accepted != config:
            raise RuntimeError(f"Worker returned a different Prefill recipe for {name}")
        result = sample_request(engine, prompt, sampler, iteration)
        print("BW1000_SPECIALIZED_SAMPLE", name, iteration,
              json.dumps({k: result[k] for k in METRICS}), flush=True)
        return result

    for name, (candidate, wrappers) in arms.items():
        report["warmup"].append(dict(arm=name, **sample(name, candidate, -1, wrappers=wrappers)))
        report["samples"][name] = []
        publish(args.out, report)
    for iteration in range(args.repeats):
        configs = list(arms.items())
        shift = iteration % len(configs)
        configs = configs[shift:] + configs[:shift]
        if iteration // len(configs) % 2:
            configs.reverse()
        for name, (candidate, wrappers) in configs:
            report["samples"][name].append(sample(name, candidate, iteration, wrappers=wrappers))
            publish(args.out, report)
    report["median"] = {
        name: {k: statistics.median(s[k] for s in report["samples"][name]) for k in METRICS}
        for name in arms
    }
    if args.capture_inputs:
        assert engine.collective_rpc("begin_attention_input_replay", timeout=60) == [True]
        sample("capture_only", control, -2)
        recorded, = engine.collective_rpc("save_attention_input_replay", timeout=120)
        report["input_replay"] = json.loads(recorded)
    if args.validate_qk_norm:
        config = recipe if recipe is not None else control
        assert config is not None
        assert engine.collective_rpc("begin_qk_norm_validation", timeout=90) == [True]
        sample("qk_norm_validation", config, -4)
        report["qk_norm_validation"], = engine.collective_rpc("finish_qk_norm_validation", timeout=90)
    if args.validate_gate_pair:
        assert recipe is not None
        assert engine.collective_rpc("begin_gate_pair_validation", timeout=90) == [True]
        sample("gate_pair_validation", recipe, -5)
        report["gate_pair_validation"], = engine.collective_rpc("finish_gate_pair_validation", timeout=90)
    if args.validate_qkv_panel:
        config = recipe if recipe is not None else control
        assert config is not None
        assert engine.collective_rpc("begin_qkv_panel_validation", timeout=90) == [True]
        sample("qkv_panel_validation", config, -6)
        report["qkv_panel_validation"], = engine.collective_rpc("finish_qkv_panel_validation", timeout=120)
    if args.profile_path:
        profile_recipe = control if recipe is None else recipe
        assert profile_recipe is not None
        engine.collective_rpc("set_profiling_wrappers", timeout=60, args=(True,))
        assert engine.collective_rpc("start_native_profile", timeout=120, args=(str(args.profile_path),)) == [0]
        try:
            report["profiled"] = sample("profiled", profile_recipe, -3)
        finally:
            assert engine.collective_rpc("stop_native_profile", timeout=360) == [0]
    report["complete"] = True
    publish(args.out, report)
    print("BW1000_SPECIALIZED_RESULT", json.dumps(report["median"]), flush=True)


if __name__ == "__main__":
    main()
