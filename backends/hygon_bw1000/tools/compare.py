"""Check BW1000 replay evidence and report medians at the frozen boundaries."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

OPERATORS = ("gemm", "attention", "softmax", "rmsnorm", "swiglu")
PHASES = ("prefill_s", "decode_s", "wall_s")
MODE = "FULL_DECODE_ONLY"
GEMM_CASE = "128x128x128-w8-s2-g4"
ATTENTION_CASE = "paired-lds-v-reverse-keys"
RMS_CASE = "single_row_full_mask"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(x):
    return math.isfinite(x) and x > 0


def l2_gate(value, name):
    require(math.isfinite(value) and 0 <= value < 0.01, f"{name} same-contract L2 failed: {value}")
    return value


def graph_row(case, base, candidate, error):
    require(case.get("graph_replay_verified"), "Expected verified HIP graph replays")
    times = case["median_us"]
    return times[base], times[candidate], times[base] / times[candidate], error


def op_row(path, name, frozen):
    if name == "gemm":
        case = read(path / ("sweep.json" if frozen else "gemm.json"))["results"]["gemm"][GEMM_CASE]
        return graph_row(case, "fp16", "candidate", l2_gate(case["l2"], name))
    if name == "attention":
        case = read(path / ("prefill-fragment-fp16.json" if frozen else "attention.json"))["32768"][ATTENTION_CASE]
        require(case["elements"] == 33554432 and case["full_matches_ready"], "Attention full boundary or output size differs")
        l2_gate(case["missing_page_l2"], "Attention with a missing page")
        return graph_row(case, "vendor_fp16", "full", l2_gate(case["pytorch_l2"], name))
    if name == "softmax":
        case = read(path / ("shared-five-fp16.json" if frozen else "softmax.json"))["results"]["softmax"]
        require(case["shape"] == [256, 32768], "Softmax shape differs")
        return graph_row(case, "fp16", "candidate", l2_gate(case["l2"], name))
    if name == "swiglu":
        case = read(path / "swiglu-entry-verified.json")
        require(case["elements"] == 50331648, "SwiGLU output size differs")
        return graph_row(case, "fp16", "candidate", l2_gate(case["l2"], name))
    stem = "rms-real-lds-full-mask" if frozen else "rmsnorm"
    rows = []
    for suffix in ("a", "b"):
        report = read(path / f"{stem}-{suffix}.json")
        require(report["shape"] == [8192, 2048] and report["dtype"] == "FP16", "RMSNorm boundary differs")
        require(report["rounds"] == 151 and report["graph_batch"] == 16, "RMSNorm replay counts differ")
        records = report["fixtures"]
        require(len(records) == 12, "Expected all real RMSNorm fixtures")
        ratios = []
        candidates = []
        baselines = []
        errors = []
        for case in records.values():
            require(case["bitwise_same"] and case["output_values"] == 16777216, "RMSNorm output verification failed")
            require(all(len(samples) == 151 for samples in case["samples_us"].values()), "RMSNorm lost samples")
            t = case["median_us"]
            baselines.append(t["fp16"])
            candidates.append(t[RMS_CASE])
            ratios.append(t["fp16"] / t[RMS_CASE])
            errors.append(l2_gate(case["relative_l2"][RMS_CASE], name))
        ratio = median(ratios)
        print(f"RMSNorm {suffix.upper()} P50 {ratio:.5f}×, {sum(x >= 1.2 for x in ratios)}/12 at 1.2×, minimum {min(ratios):.5f}×")
        rows.append((median(baselines), median(candidates), ratio, max(errors)))
    return rows[1]


def decode_audit(records):
    for sample in records:
        audit = sample["audit"]
        require([x for x in audit["scheduled_items"] if x > 1] == [8192] * 4, "Expected four 8K Prefill chunks")
        require(audit["graph_replays"] == 127, "Expected 127 Decode graph replays")


def compare_pair(path, frozen):
    names = ("bf16-verified-repeat.json", "replay-packed-k-verification.json") if frozen else ("bf16.json", "w8a8.json")
    bf16, w8a8 = (read(path / name) for name in names)
    require(bf16["completed"] and w8a8["complete"], "Incomplete end-to-end comparison")
    require(bf16["effective_graph_mode"] == w8a8["graph_mode"] == MODE, "Graph modes differ")
    require(bf16["effective_cache"]["block_size"] == 64 and
            bf16["effective_cache"]["num_gpu_blocks"] == w8a8["kv_pages"] == 520, "KV configuration differs")
    for key in ("input_sha256", "output_sha256"):
        require(bf16[key] == w8a8[key], "Token trajectories differ")
    require(bf16["aiter_prefill_calls"] == 192 and bf16["aiter_capture_calls"] == 48, "Official BF16 did not use the expected AITER path")
    require(w8a8["captured"]["packed_k_decode"] == 48, "Packed Decode kernel was not captured by 48 layers")
    for doc in (bf16, w8a8):
        options = doc["options"]
        require(options["tensor_parallel_size"] == options["max_num_seqs"] == 1 and
                options["max_num_batched_tokens"] == 8192 and options["max_model_len"] == 32896,
                "Unexpected inference workload or parallelism")
        require(len(doc["samples"]) == 5, "Expected five measured requests per arm")
        decode_audit(doc["samples"])
    require(bf16["native_dispatch"]["pci_bus_id"] == w8a8["audit"]["pci_bus_id"], "Arms ran on different cards")
    for s in w8a8["samples"]:
        require(s["audit"]["attention_kv_lengths"] == dict.fromkeys(("8192", "16384", "24576", "32768"), 48),
                "Expected all four Prefill Attention branches at all 48 layers")
    print("Phase        BF16 (s)        W8A8 (s)       Speedup")
    for display, phase in zip(("Prefill", "Decode", "Request"), PHASES):
        a, b = (median(row[phase] for row in doc["samples"]) for doc in (bf16, w8a8))
        require(positive(a) and positive(b), f"Invalid {phase} timing")
        print(f"{display:<10}  {a:12.6f}  {b:14.6f}  {a/b:11.5f}×")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--only", choices=("pair", "operators"))
    parser.add_argument("--ops", nargs="+", choices=OPERATORS, default=OPERATORS)
    args = parser.parse_args()
    path, frozen = (args.evidence, True) if args.run is None else (args.run, False)
    if args.only != "operators":
        compare_pair(path, frozen)
    if args.only != "pair":
        records = [(name, op_row(path, name, frozen)) for name in args.ops]
        print("Operator     FP16 (us)        Custom (us)    Speedup        L2")
        for name, (fp16, custom, speedup, l2) in records:
            require(positive(fp16) and positive(custom), f"Invalid {name} timing")
            print(f"{name:<10}  {fp16:11.3f}  {custom:16.3f}  {speedup:9.5f}×  {l2:10.6%}")


if __name__ == "__main__":
    main()
