"""Audit both b899412 A/A runs; publish only timing, method and dispatch metadata."""

import argparse
import json
import statistics
from pathlib import Path

from device_image import aa, sha


def read(p):
    return json.loads(p.read_bytes())


def one(op, pair, profile):
    lib = "libbw1000-attention-wave-fragment-pairs.so"
    report = read(op / "attention.json")["32768"]["paired-lds-v-reverse-keys"]
    binary = sha((op / lib).read_bytes())
    assert (
        report["elements"] == 33554432 and report["graph_replay_verified"] and report["full_matches_ready"]
    )
    assert max(report["pytorch_l2"], report["missing_page_l2"]) < 0.01
    assert len({(x / "image.txt").read_text() for x in [op, pair, profile]}) == 1
    assert len({(x / "device.txt").read_text() for x in [op, pair, profile]}) == 1
    for x in (pair, profile):
        proof = read(x / "attention-loaded.json")
        assert proof == {"variant": 123, "binary": binary, "keys": 32768}
        assert sha((x / lib).read_bytes()) == binary
    controls = [read(pair / "bf16.json"), read(pair / "w8a8.json")]
    b, w = controls
    assert b["completed"] and w["complete"]
    assert b["effective_graph_mode"] == w["graph_mode"] == "FULL_DECODE_ONLY"
    assert b["aiter_prefill_calls"] == 192 and b["aiter_capture_calls"] >= 48
    assert w["captured"]["packed_k_decode"] == 48
    assert b["input_sha256"] == w["input_sha256"] and b["output_sha256"] == w["output_sha256"]
    assert b["native_dispatch"]["pci_bus_id"] == w["audit"]["pci_bus_id"]
    for ctl in controls:
        assert len(ctl["samples"]) == 5
        for row in ctl["warmup"] + ctl["samples"]:
            assert row["output_token_sha256"] == b["output_sha256"]
            a = row["audit"]
            assert a["graph_replays"] == 127 and a["frozen_output_steps"] == 128
            assert [x for x in a["scheduled_items"] if x > 1] == [8192] * 4
            if ctl is w:
                assert a["feature_dispatch"]["wave_token_query"] == 144
                assert a["feature_dispatch"]["wave_fragment_schedule"] == 48
                assert a["attention_kv_lengths"] == {str(n * 8192): 48 for n in range(1, 5)}
    keys = ("prefill_s", "decode_s", "wall_s")
    for d in controls:
        assert all(d["median"][k] == statistics.median(s[k] for s in d["samples"]) for k in keys)
    stats = read(profile / "module-times.json")
    assert stats["dispatch"]["graph_replays"] == 127
    return dict(
        device=(op / "device.txt").read_text().split()[0],
        image=(op / "image.txt").read_text().strip(),
        binary=binary,
        operator=report,
        fixed={
            label: {"samples": [{k: r[k] for k in keys} for r in d["samples"]], "median": d["median"]}
            for label, d in zip(("bf16", "frozen"), controls)
        },
        speedups={k: b["median"][k] / w["median"][k] for k in keys},
        aiter_prefill=b["aiter_prefill_calls"],
        aiter_graph=b["aiter_capture_calls"],
        graph_replays=127,
        token_query=144,
        fragment123=48,
        packed_k_decode=48,
        prefill_chunks_ms=stats["prefill_chunks"],
        profile={
            k: {key: val[key] for key in ("device_sum_ms", "classified_ms", "share_pct")}
            for k, val in stats["phases"].items()
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    base = p.parse_args()
    report = {}
    lib = "libbw1000-attention-wave-fragment-pairs.so"
    for suffix in ("a", "aa"):
        folders = [base.folder / f"{name}-{suffix}" for name in ("op", "pair", "prof")]
        report[suffix] = one(*folders)
    assert report["a"]["device"] == report["aa"]["device"]
    receipt = read(base.folder / "op-aa" / "attention-build.json")
    assert receipt["report"] == sha((base.folder / "op-aa" / "attention.json").read_bytes())
    assert receipt["binary"] == report["aa"]["binary"]
    assert receipt["source"] == "c065ebd9bb9a82af9b952c12ed4b786e74bc07cd6efa08c7400858a62e4fc0d9"
    report["kernel"] = aa([base.folder / x / lib for x in ("op-a", "op-aa")])
    assert report["kernel"]["same_code"]
    base.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
