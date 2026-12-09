"""Summarize the fixed-trajectory 910C C8 Fixpipe serial vs. pipeline Prefill A/B."""

import argparse
import json
from pathlib import Path
import random
from statistics import median


LABELS = {
    "prefill_s": "Prefill",
    "decode_s": "Decode",
    "wall_s": "整请求",
}
ARMS = ("serial", "pipe8")


def paired_interval(groups):
    """Bootstrap paired median savings, preserving the two run orders."""
    rng = random.Random(20261206)
    boot = sorted(
        median(value for group in groups for value in rng.choices(group, k=len(group)))
        for _ in range(20_000)
    )
    return boot[499], boot[19499]


def describe(samples, key):
    serial = [p["serial"][key] * 1000 for p in samples]
    pipe8 = [p["pipe8"][key] * 1000 for p in samples]
    delta = [a - b for a, b in zip(serial, pipe8)]
    groups = [
        [v for p, v in zip(samples, delta) if tuple(p["order"]) == order]
        for order in (ARMS, ARMS[::-1])
    ]
    left, right = paired_interval(groups)
    return dict(
        phase=LABELS[key],
        serial_p50_ms=median(serial),
        pipe8_p50_ms=median(pipe8),
        speedup=median(serial) / median(pipe8),
        paired_p50_saved_ms=median(delta),
        paired_ci95_ms=[left, right],
        paired_wins=sum(v > 0 for v in delta),
        order_p50_saved_ms=[median(group) for group in groups],
        paired_saved_ms=delta,
    )


def summarize(j, candidate_manifest=None):
    assert j["completed"] and j["host_modes"] == ["arg_cache"]
    assert j["prefill_swiglu_arms"] == list(ARMS)
    assert j["physical_devices"] == [2 * j["physical_board"], 2 * j["physical_board"] + 1]
    conf = j["config"]
    assert (conf["input_tokens"], conf["output_tokens"], conf["prefill_chunk"]) == (32768, 128, 32768)
    assert conf["graph"] == "FULL_DECODE_ONLY" and conf["config"]["tensor_parallel_size"] == 2
    assert j["decode_graph_for_both_arms"] == "down"
    samples = j["samples"]
    assert len(j["warmups"]) == 2 and len(samples) == 12
    for collection in (j["warmups"], samples):
        for i, pair in enumerate(collection):
            assert tuple(pair["order"]) == (ARMS if i % 2 == 0 else ARMS[::-1])
    previous_gate = {}
    previous_host = {}
    expected = None
    if candidate_manifest is not None:
        names = ("gate_half_vllm_overlay.py", "c8_fixpipe_runtime.py", "c8_pipeline_runtime.py",
                 "swiglu_quant_native_runtime.py")
        expected = {
            "native_objects": candidate_manifest["native_objects"],
            "worker_files": {name: candidate_manifest["worker_files"][name] for name in names},
        }
    for pair in j["warmups"] + samples:
        for arm in pair["order"]:
            request = pair[arm]
            assert request["decode_graph_replays"] == 127
            host_workers = sorted(request["host_workers"], key=lambda x: x["rank"])
            gate_workers = sorted(request["gate_half_workers"], key=lambda x: x["rank"])
            assert [w["rank"] for w in host_workers] == [0, 1] == [w["rank"] for w in gate_workers]
            for host, gate in zip(host_workers, gate_workers):
                rank = gate["rank"]
                assert host["graph_fallbacks"] == {} and host["verified_layers"] == 48 * 127
                if rank in previous_host:
                    assert host["graph_calls"] - previous_host[rank]["graph_calls"] == 127
                    assert gate["fused_calls"] - previous_gate[rank]["fused_calls"] == 48
                    assert gate["candidate_calls"] - previous_gate[rank]["candidate_calls"] == (48 if arm == "pipe8" else 0)
                assert gate["prefill_candidate"] == (arm == "pipe8") and gate["candidate_fallbacks"] == 0
                if expected is not None and gate.get("candidate_artifacts") != expected:
                    raise ValueError(f"Rank {rank} did not report the staged C8 candidate for {arm}")
                previous_gate[rank] = gate
                previous_host[rank] = host
            assert request["output_token_sha256"] == j["trajectory_sha256"]
    accuracy = {}
    for arm in ARMS:
        proof = j["full_tail_reference"][arm]
        assert sorted(w["rank"] for w in proof) == [0, 1]
        cases = [dict(rank=rank["rank"], **c) for rank in proof for c in rank["full_checks"]]
        assert len(cases) == 4 and all(c["rows"] == 262144 for c in cases)
        assert all(c["relative_l2"] < 0.01 for c in cases)
        assert all(w["zero_rows"] == 32 and len(w["checks"]) == 3 for w in proof)
        accuracy[arm] = dict(
            checked_elements=sum(c["values"] for c in cases),
            peak_relative_l2=max(c["relative_l2"] for c in cases),
            peak_scale_relative_l2=max(c["scale_relative_l2"] for c in cases),
            sampled_gate_to_output_peak_l2=max(c["relative_l2"] for w in proof for c in w["checks"]),
            cases=cases,
        )
    summary = dict(
        phases=[describe(samples, key) for key in LABELS],
        pairs=len(samples),
        warmup_pairs=len(j["warmups"]),
        accuracy=accuracy,
        board=j["physical_board"],
        physical_devices=j["physical_devices"],
    )
    if expected is not None:
        summary["candidate_artifacts"] = expected
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--candidate-manifest", type=Path)
    args = parser.parse_args()
    raw = args.result
    manifest = json.loads(args.candidate_manifest.read_text(encoding="utf-8")) if args.candidate_manifest else None
    result = summarize(json.loads(raw.read_text(encoding="utf-8")), manifest)
    output = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    raw.with_name("summary.json").write_text(output, encoding="utf-8")
    print(output, end="")

