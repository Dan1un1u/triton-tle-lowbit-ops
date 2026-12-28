"""Verify one P800 replay. Keep fixed trajectories and natural generation separate."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

from check_attention import ENTRY, FROZEN, STEM, digest, require, verify_sample, verify_tail
from stage import check_stage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))
sys.path.insert(0, str(HERE / "evaluation"))

from p800_portable_progress import INPUT_HASH, OUTPUT_HASH
from verify_device_route_model import CONFIG_FIELDS, METRICS, sample_medians, summarize
from holdout_report import compare


def load(path):
    return json.loads(path.read_bytes())


def fixed(data, arm, custom, binary):
    require(data["arm"] == arm and data["completed"] is True and data["device_uuid"]
            and data["device_uuid"] == custom["device_uuid"], f"Wrong arm, incomplete or different card: {arm}")
    require(data["input_sha256"] == INPUT_HASH and data["output_sha256"] == OUTPUT_HASH
            and (data["input_tokens"], data["output_tokens"]) == (32768, 128)
            and data["effective_graph_mode"] == "FULL_DECODE_ONLY", "Unexpected trajectory or graph")
    options = data["options"]
    for key in CONFIG_FIELDS:
        require(options[key] == custom["options"][key], f"{arm} differs on {key}")
    require(options["block_size"] == 128 and options["max_num_batched_tokens"] == 8192
            and options["tensor_parallel_size"] == options["max_num_seqs"] == 1
            and not options["enable_prefix_caching"] and not options["enforce_eager"]
            and options["enable_chunked_prefill"], "Unexpected graph configuration")
    require(options.get("quantization") == (None if arm == "bf16" else "compressed-tensors")
            and data["native_dispatch"]["dense_probe"]["parameters"]["weight"] ==
            ("torch.bfloat16" if arm == "bf16" else "torch.int8"), "Unexpected model precision")
    require(len(data["samples"]) == (18 if arm == "portable" else 9), "Need 9 official runs or 9 custom pairs")
    shape = [8192] * 4 + [1] * 127
    for row in data["samples"]:
        audit = row["audit"]
        require(audit["graph_replays"] == 127 and audit["frozen_output_steps"] == 128
                and not audit.get("natural_sampling") and row["output_token_sha256"] == OUTPUT_HASH
                and audit["scheduled_items"] in (shape, shape + [0]), "Wrong sample or scheduling")
        if arm == "portable":
            verify_sample(row, binary)
    samples = [r for r in data["samples"] if r.get("projection_arm", "candidate") == "candidate"]
    return dict(medians_s=sample_medians(samples, arm),
                samples_s={m: [s[m] for s in samples] for m in METRICS})


def timing(row):
    times = {}
    for name in ("fp16", "bf16", "custom"):
        values = row["samples"][name]
        require(len(values) == 9 and all(math.isfinite(v) and v > 0 for v in values), "Invalid timing")
        times[name] = median(values)
        require(times[name] == row["ms"][name], "Wrong single-operator median")
    return dict(ms=times, fp16_speedup=times["fp16"] / times["custom"])


def boundary(path, layer, contexts, build, uuid):
    data = load(path)
    require(data["after_aggregate_audit"] and data["uuid"] == uuid and data["layer"] == layer,
            "Wrong boundary card, layer or incomplete output audit")
    require(set(data["by_context"]) == set(contexts)
            and data["short_sha"] == build["early"]
            and data["history"] == {k: build["binary"] for k in contexts if int(k) > 16384},
            "Wrong boundary inputs or binary")
    result = {}
    for ctx in [*contexts, "aggregate"]:
        row = data["aggregate"] if ctx == "aggregate" else data["by_context"][ctx]
        result[ctx] = dict(device=timing(row), host=timing(row["host"]))
        if ctx != "aggregate":
            ref = row["pytorch"]
            require(ref["checked_values"] == 33554432 and 0 <= ref["l2"] < .01,
                    f"Invalid full reference for {layer}/{ctx}")
            result[ctx].update(l2=ref["l2"], repairs=row["repairs"], contract=ref["contract"])
            if "algorithm_l2" in ref:
                result[ctx].update(pv_algorithm_l2=ref["algorithm_l2"],
                                   int8_fraction=ref["fraction_after_repairs"])
    return result


def verify(roots, include_boundary, include_quality):
    for path in roots.values():
        check_stage(path)
        require(not (path / "profile-only").exists(), "Cannot use XProfiler timings")
    path = roots["portable"]
    build = load(path / "k640-build.json")
    binaries = {k: build[k] for k in ("binary", "early", "sampler")}
    require(binaries["binary"] != FROZEN, "Retired history binary")
    for key, name in (("binary", f"long_variant/{STEM}"), ("early", "p800_critical_early_kv"),
                      ("sampler", "px_sample_pipe")):
        require(binaries[key] == digest(path / (name + ".xpubin")), "Binary changed")
    require("shared/backends/kunlun_p800/moe_scales.py" in build["sources"], "Missing scale fix")
    for target, sig in build["sources"].items():
        require(digest(path / target) == sig, f"Staged source changed: {target}")
    raw = {}
    sources = {}
    for arm, root in roots.items():
        tag = ENTRY if arm == "portable" else "official-hot-" + arm
        require((root / (tag + ".status")).read_text().strip() == "0", f"Failed process: {arm}")
        raw[arm] = load(root / "results" / (tag + ".json"))
        meta = load(root / "replay-source.json")
        sources[arm] = dict(commit=meta["commit"], dirty=bool(meta["source_changes"]))
    custom = raw["portable"]
    uid = custom["device_uuid"]
    tails = load(path / (STEM + ".json"))
    verify_tail(tails, binaries["binary"], uid)
    verified = summarize(custom, 9)
    require(len({r["vllm"] for r in raw.values()}) == 1, "vLLM versions differ")
    scores = {arm: fixed(data, arm, custom, binaries["binary"]) for arm, data in raw.items()}
    med = scores["portable"]["medians_s"]
    require(med == verified["medians_s"]["candidate"], "Used the wrong expert route")
    gains = {k: {m: scores[k]["medians_s"][m] / med[m] for m in METRICS} for k in ("bf16", "w8a8")}
    with (path / (ENTRY + ".log")).open(errors="replace") as log:
        checked = sum("P800_MOE_SCALE_AUDIT ok gate_up down" in line for line in log)
    outputs = dict(sources=sources, binaries=binaries, fixed=scores, speedup=gains,
                   vllm=custom["vllm"], same_card=True, verified_page_layouts=len(verified["layout_proof"]["candidate"]),
                   tail={k: dict(checked=v["pytorch"]["checked_values"], l2=v["pytorch"]["l2"],
                                 pv_algorithm_l2=v["pytorch"].get("algorithm_l2"),
                                 int8_fraction=v["pytorch"].get("fraction_after_repairs"),
                                 repairs=v["candidate_fallback_tiles"]) for k, v in tails.items()},
                   graph=custom["effective_graph_mode"], live_decode=custom["live_decode_capture"],
                   graph_replays_each=127, long_calls_each={"24576": 96, "32768": 96},
                   input_sha256=INPUT_HASH, fixed_output_sha256=OUTPUT_HASH,
                   custom_loader_checks=checked)
    require(outputs["custom_loader_checks"] == 48, "Run the load-time scale audit on all 48 layers")
    if include_boundary:
        outputs["attention"] = {
            "layer0": boundary(path / "boundary-four-0.json", 0, ("8192", "16384", "24576", "32768"), build, uid),
            "layer47": boundary(path / "boundary-tail-47.json", 47, ("32768",), build, uid),
        }
    if include_quality:
        quality = {arm: load(root / "results" / ("holdout-" + ("custom" if arm == "portable" else arm)
                                                 + ".json")) for arm, root in roots.items()}
        require(quality["portable"]["binaries"] == binaries and quality["portable"]["device_uuid"] == uid,
                "Natural and fixed replays use different cards or binaries")
        outputs["independent"] = compare(quality)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("bf16", "w8a8", "custom"):
        parser.add_argument("--" + label, required=True, type=Path)
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    try:
        result = verify(dict(bf16=args.bf16, w8a8=args.w8a8, portable=args.custom), args.boundary, args.quality)
    except (AssertionError, KeyError, OSError, ValueError) as error:
        parser.error(f"Invalid P800 replay: {error}")
    print(json.dumps(result, indent=2, allow_nan=False))
