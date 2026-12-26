"""Verify path selection and report paired fixed-trajectory evidence without paths."""

import argparse
import json
import statistics
from pathlib import Path

from risk import first_layers

TIMES = ("prefill_s", "decode_s", "wall_s")


def audit(data):
    assert data["complete"] and data["arm"] == "interleaved" and not data["natural"]
    assert data["graph_mode"] == "FULL_DECODE_ONLY"
    assert data["dispatch"]["visible_devices"] == 1
    assert data["pages"] == 520 and data["input_tokens"] == 32768 and data["output_tokens"] == 128
    assert data["capture"]["packed_k_decode"] == data["capture"]["matrix_value_decode"] == 48
    assert data["chunk"] == 8192
    arms = ("frozen", "pv")
    cov = data["coverage"]
    expected = {n: len(v) for n, v in cov.items() if v}
    assert "32768" in expected
    if "8192" in expected:
        assert set(map(int, data["coverage"]["8192"])) == first_layers(data["variant"])
    assert len(data["warmup"]) == 4 and data["samples"]
    trajectory = set()
    samples = []
    for i, row in enumerate(data["warmup"] + data["samples"]):
        index = i // 2 - 2
        assert index == row["round"]
        arm = arms[(index + i) % 2]
        assert arm == row["arm"]
        trajectory.add(row["output_token_sha256"])
        a = row["audit"]
        assert a["graph_replays"] == 127 and a["frozen_output_steps"] == 128
        assert [x for x in a["scheduled_items"] if x > 1] == [8192] * 4
        assert a["attention_kv_lengths"] == {str(n * 8192): 48 for n in range(1, 5)}
        f = a["feature_dispatch"]
        assert f["matrix_key_pages"] == f["matrix_value_pages"] == 192
        replaced = 0
        tail = 0
        retries = 0
        if arm == "pv":
            pv = a["pv"]
            assert pv["variant"] == data["variant"] and pv["by_keys"] == expected
            assert pv["calls"] == sum(expected.values())
            assert pv["fit_layers"] == len(set().union(*(set(v) for v in cov.values())))
            retries = pv["rescue_waves"]
            assert 0 <= retries <= pv["waves_per_launch"] * pv["calls"]
            tail = expected["32768"]
            replaced = pv["calls"] - tail
        else:
            assert a["pv"] is None
        assert f.get("wave_token_query", 0) == 144 - replaced
        assert f.get("wave_fragment_schedule", 0) == 48 - tail
        if index >= 0:
            samples.append(dict(arm=arm, round=index, retries=retries, **{k: row[k] for k in TIMES}))
    assert len(trajectory) == 1 and len(samples) % 2 == 0
    a, b = ([s for s in samples if s["arm"] == arm] for arm in arms)
    assert all(x["round"] == y["round"] for x, y in zip(a, b, strict=True))
    for arm, rs in zip(arms, (a, b), strict=True):
        for k in TIMES:
            assert data["median"][arm][k] == statistics.median(r[k] for r in rs)
    return dict(
        policy=data["policy"],
        binary=data["binary"],
        stage=data["stage"],
        coverage=cov,
        model="Qwen3-30B-A3B-Instruct-2507",
        device=data["dispatch"]["pci_bus_id"],
        graph=data["graph_mode"],
        replays=127,
        captured_packed_k=48,
        chunk=8192,
        fixed_output=trajectory.pop(),
        controls=dict(token_query=144, fragment=48),
        hits=expected,
        rounds=len(a),
        samples=samples,
        median=data["median"],
        paired_saving_ms={k: [1000 * (x[k] - y[k]) for x, y in zip(a, b, strict=True)] for k in TIMES},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paired", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summary = audit(json.loads(args.paired.read_bytes()))
    print(summary["policy"], summary["median"], summary["hits"])
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
