"""Check the replay and compare it with an explicitly supplied same-card BF16 run."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

TAG = "split-decode-query-scales-fused"
METRICS = ("prefill_s", "decode_s", "wall_s")
REQUEST_FIELDS = ("input_tokens", "output_tokens", "input_sha256", "output_sha256", "effective_graph_mode")
CONFIG_FIELDS = (
    "tokenizer", "tensor_parallel_size", "max_model_len", "max_num_batched_tokens", "max_num_seqs",
    "block_size", "enable_chunked_prefill", "enable_prefix_caching", "num_gpu_blocks_override",
    "async_scheduling", "enforce_eager", "compilation_config",
)


def sample_medians(samples, label):
    if not samples:
        raise ValueError(f"{label} has no measured samples")
    for index, row in enumerate(samples, 1):
        for key in METRICS:
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"{label} sample {index} has an invalid {key}")
    return {key: median(row[key] for row in samples) for key in METRICS}


def official_comparison(path, custom, candidate_medians):
    official = json.loads(path.read_text(encoding="utf-8"))
    if official.get("arm") != "bf16" or official.get("completed") is not True:
        raise ValueError("Expected a completed official BF16 result from replay.sh bf16")

    uuid = custom.get("device_uuid")
    if not uuid or not official.get("device_uuid"):
        raise ValueError("Both results must contain a verified card UUID. Rerun with the current replay.sh.")
    if official["device_uuid"] != uuid:
        raise ValueError(f"Card UUID mismatch: BF16 {official['device_uuid']} vs custom {uuid}")

    for field in REQUEST_FIELDS:
        if field not in official or field not in custom or official[field] != custom[field]:
            raise ValueError(f"Request or graph mismatch in {field}")
    bf16_options, custom_options = official["options"], custom["options"]
    for field in CONFIG_FIELDS:
        if field not in bf16_options or field not in custom_options or bf16_options[field] != custom_options[field]:
            raise ValueError(f"Request or graph mismatch in options.{field}")

    output_tokens = custom["output_tokens"]
    for label, report in (("Official BF16", official), ("Custom", custom)):
        for row in report["samples"]:
            audit = row["audit"]
            if (audit["graph_replays"] != output_tokens - 1
                    or audit["frozen_output_steps"] != output_tokens
                    or row["output_token_sha256"] != custom["output_sha256"]):
                raise ValueError(f"{label} sample does not match the fixed output trajectory and graph replay count")

    bf16 = sample_medians(official["samples"], "Official BF16")
    return {
        "official_bf16": {
            "path": str(path.resolve()), "device_uuid": uuid,
            "sample_count": len(official["samples"]), "medians_s": bf16,
        },
        "speedup": {key: bf16[key] / candidate_medians[key] for key in METRICS},
        "gap_to_1_5x_ms": 1000 * (candidate_medians["wall_s"] - bf16["wall_s"] / 1.5),
    }


def summarize(report, repeats):
    if not __debug__:
        raise ValueError("P800 release checks need Python assertions enabled")
    assert report["completed"] and report["effective_graph_mode"] == "FULL_DECODE_ONLY"
    assert (report["input_tokens"], report["output_tokens"]) == (32768, 128)
    options = report["options"]
    assert (options["max_num_batched_tokens"], options["tensor_parallel_size"], options["max_num_seqs"]) == (8192, 1, 1)
    assert report["qk_pipeline_capture"] == {"fp16": 96, "staged": 96}
    assert report["write_slot_audit"]["status"] == "ok"
    assert report["bounded_route_cases"]["maximum_padding"] == 73600
    assert report["bounded_route_model_audit"] == {"calls": 192, "checks": 192}
    logits = report["projection_logits"]
    assert logits["rows"] == 128 and logits["different_logit_rows"] == 0
    assert logits["different_argmax_rows"] == []
    if "layout_proof" not in report:
        raise ValueError("Missing layout_proof. Use the current P800 entry point.")
    layouts = report["layout_proof"]
    refs, checks = layouts["stock"], layouts["candidate"]
    assert len(refs) == len(checks) == 4
    assert len({r["page_order_sha256"] for r in refs}) == 4
    for i, (ref, check) in enumerate(zip(refs, checks)):
        assert ref["slot"] == check["slot"] == i and ref["pages"] == check["pages"] == 257
        assert len(ref["page_order_sha256"]) == 64
        assert ref["page_order_sha256"] == check["page_order_sha256"]
        assert ref["logits"]["rows"] == 128 and len(ref["logits"]["full_logits_sha256"]) == 64
        assert check["routes"] == {"calls": 192, "checks": 192}
        assert check["logits"] == dict(rows=128, max_relative_l2=0, different_logit_rows=0,
                                       different_argmax_rows=[])
    rows = {"stock": [], "candidate": []}
    for index, row in enumerate(report["samples"]):
        order = ("stock", "candidate") if (index // 2) % 2 == 0 else ("candidate", "stock")
        arm = order[index % 2]
        assert row["projection_arm"] == arm and row["audit"]["graph_replays"] == 127
        assert row["projection"]["calls"] == {"qkv": 192, "o": 192, "qscale": 192}
        assert row["scheduled_norm_calls"] == row["sram_norm_calls"] == 380
        assert row["mixed_sram_down"]["calls"] == row["paired_gate"]["calls"] == 192
        assert row["write_slot_checks"] == {"checks": 4, "hits": 188}
        assert row["bounded_routes"] == {"calls": 192 if arm == "candidate" else 0, "checks": 0}
        assert row["long_history_binaries"] == {
            "24576": "p800_history_640_depth3", "32768": "p800_history_640_depth3",
        }
        rows[arm].append(row)
    if len(rows["stock"]) != repeats or len(rows["candidate"]) != repeats:
        raise ValueError(f"Expected {repeats} completed stock/candidate pairs")

    medians = {arm: sample_medians(samples, arm) for arm, samples in rows.items()}
    savings = {
        key: [1000 * (a[key] - b[key]) for a, b in zip(rows["stock"], rows["candidate"], strict=True)]
        for key in METRICS
    }
    return dict(
        medians_s=medians, paired_saving_ms={key: median(values) for key, values in savings.items()},
        faster_pairs={key: sum(value > 0 for value in values) for key, values in savings.items()},
        minmax_saving_ms={key: [min(values), max(values)] for key, values in savings.items()},
        samples_ms=savings, route_cases=report["bounded_route_cases"],
        model_audit=report["bounded_route_model_audit"], logits=logits, layout_proof=layouts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9, help="number of measured stock/candidate pairs")
    parser.add_argument("--bf16-json", type=Path, help="official BF16 result for this card and request")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    try:
        if Path(f"{TAG}.status").read_text().strip() != "0":
            raise ValueError("The custom replay did not complete successfully")
        report = json.loads(Path("results", f"{TAG}.json").read_text(encoding="utf-8"))
        summary = summarize(report, args.repeats)
        if args.bf16_json is not None:
            summary.update(official_comparison(args.bf16_json, report, summary["medians_s"]["candidate"]))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    output = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    Path("device-route-verified-summary.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
