"""Check the fixed-request pair and print comparable wall-clock medians."""

import hashlib
import json
from pathlib import Path
import sys


def verify_tail(worker, expected):
    if worker.get("prefill_source_sha256") != expected:
        raise ValueError(f"rank {worker['rank']}: unexpected Attention source")
    observations = worker.get("prefill_domain_guard", {})
    for context in ("24576", "32768"):
        if observations.get(context, {}).get("calls") != 48:
            raise ValueError(f"rank {worker['rank']}: expected 48 calls at {context}, got {observations}")


def main():
    reports = Path(sys.argv[1])
    tag, mode = sys.argv[2:4]
    arms = {}
    source = Path(__file__).resolve().parents[3] / "qwen3_int8/t150_prefill_attention.py"
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    for arm in ("bf16", "w8a8"):
        directory = reports / f"{tag}-{arm}"
        row = json.loads((directory / "requests.json").read_bytes())
        assert row["completed"] and row["effective_graph"] == "FULL_DECODE_ONLY"
        assert row["input_tokens"] == 32768 and row["output_tokens"] == 128
        assert row["options"]["max_num_batched_tokens"] == 8192 and row["effective_kv_blocks"] == 258
        assert row["options"]["max_num_seqs"] == 1 and row["options"]["tensor_parallel_size"] == 2
        assert len(row["samples"]) == (1 if mode == "profile-decode" else 2)
        for sample in row["samples"]:
            assert sorted(w["rank"] for w in sample["workers"]) == [0, 1]
            assert all(w["graph_replays"] == 127 for w in sample["workers"])
            if arm == "w8a8" and mode != "profile-decode":
                for worker in sample["workers"]:
                    verify_tail(worker, expected)
            if mode == "profile-decode":
                assert all(len(w["decode_graph_segments"]) == 8 for w in sample["workers"])
        if mode == "profile-prefill":
            for rank in (0, 1):
                assert (directory / f"prefill-rank{rank}.json").stat().st_size
        arms[arm] = row
    bf16, w8a8 = (arms[arm] for arm in ("bf16", "w8a8"))
    for key in ("input_token_sha256", "output_token_sha256"):
        assert bf16[key] == w8a8[key]
    assert bf16["floating_moe"] == "ixformer" and bf16["attention"] == "prefill-decode"
    assert not bf16["portable"] and w8a8["portable"]
    for arm, row in arms.items():
        print(arm, row["median"])
        for worker in row["samples"][0]["workers"]:
            if guards := worker.get("prefill_domain_guard"):
                print("rank", worker["rank"], "guarded Prefill", guards)
    timing = {"bf16": bf16["median"], "w8a8": w8a8["median"]}
    for key in ("prefill_s", "decode_s", "wall_s"):
        print(f"{key} speedup = {timing['bf16'][key] / timing['w8a8'][key]:.3f}x")
    (reports / tag / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    main()
