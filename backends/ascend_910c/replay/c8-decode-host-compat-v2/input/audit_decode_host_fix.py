"""Verify compatible graph arguments and compare per-step host cost."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


MODES = ("stock", "arg_cache", "rank_affinity")


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def timing(rows, arm, field):
    return [entry[arm][field] * 1000 for entry in rows]


def speed_summary(rows, mode, baselines, field):
    values = timing(rows, mode, field)
    return dict(median_ms=median(values), samples_ms=values,
                ratios={key: value / median(values) for key, value in baselines.items()})


def profiles(arms):
    reports = {}
    for mode in MODES:
        reports[mode] = []
        for run in arms[mode]:
            ranks = []
            for rank, device in zip(run["graph"], run["device"], strict=True):
                assert rank["rank"] == device["rank"]
                values = rank["updates"]
                if len(values) == 128:
                    values = values[1:]
                assert len(values) == len(device["steps"]) == 127
                wall, cpu = zip(*values)
                off = [a - b for a, b in values]
                ranks.append({
                    "rank": rank["rank"], "count": len(values),
                    "update_wall_ms": sum(wall) / 1000, "update_thread_cpu_ms": sum(cpu) / 1000,
                    "update_off_cpu_ms": sum(off) / 1000,
                    "median_update_wall_us": median(wall), "median_update_thread_cpu_us": median(cpu),
                    "device_step_median_ms": median(x["device_step_ms"] for x in device["steps"]),
                    "execute_median_us": median(x["worker_execute_us"] for x in device["steps"]),
                    "sampling_median_us": median(x["worker_sample_us"] for x in device["steps"]),
                })
            reports[mode].append(dict(decode_ms=run["request"]["decode_s"] * 1000, ranks=ranks))
    return reports


def main(root, output):
    pair = output / "w8a8/paired"
    assert "Replaying aclgraph" in (pair / "aclgraph.txt").read_text()
    assert (pair / "arm-exit-status").read_text().strip() == "0"
    timed, now_pin = load(pair / "c8-result.json")
    baseline, before_pin = load(root / "c8-fixed-decode-verify-v1/report.json")
    diagnosis, diag_pin = load(root / "c8-decode-regression-trace-v1/report.json")
    assert timed["completed"] and baseline["completed"] and diagnosis["completed"]
    assert timed["config"] == diagnosis["config"] and timed["physical_devices"] == [2, 3]
    assert timed["decode_graph_for_both_arms"] == "down"
    assert timed["prefill_down_binary"] == baseline["prefill_down_binary"]
    proof = timed["arg_reference"]
    assert [x["rank"] for x in proof] == [0, 1]
    assert all(x["graph_calls"] == 127 and x["verified_layers"] == 127 * 48 for x in proof)
    assert timed["trajectory_sha256"] == baseline["trajectory_sha256"]
    times, parity = {}, {}
    for label, rows, expected in (("fixed", timed["samples"], 12), ("natural", timed["natural"], 6)):
        assert len(rows) == expected
        for mode in MODES:
            for row in rows:
                if label == "fixed":
                    assert row[mode]["output_token_sha256"] == baseline["trajectory_sha256"]
                    assert any(x["replaced"] == 128 for x in row[mode]["fixed_decode_workers"])
                else:
                    assert not row[mode]["fixed_decode_workers"]
        references = {label_: baseline["timings"][f"bf16_{label_}"][label]["median_ms"]["decode"]
                      for label_ in ("before", "after")}
        times[label] = {}
        for mode in MODES:
            row = speed_summary(rows, mode, references, "decode_s")
            delta = [(item["stock"]["decode_s"] - item[mode]["decode_s"]) * 1000 for item in rows]
            row["paired_saved_ms"] = median(delta)
            row["paired_faster"] = sum(x > 0 for x in delta)
            row["prefill_median_ms"] = median(timing(rows, mode, "prefill_s"))
            row["whole_median_ms"] = median(timing(rows, mode, "wall_s"))
            times[label][mode] = row
        parity[label] = {arm: sum(row["stock"]["output_token_sha256"] == row[arm]["output_token_sha256"] for row in rows)
                         for arm in MODES if arm != "stock"}
    result = dict(completed=True, config=timed["config"], logical_dies=[2, 3], timed_report_sha256=now_pin,
                  diagnosis_sha256=diag_pin, baseline_sha256=before_pin, timing=times,
                  reference=proof, same_tokens=parity, host_profiles=profiles(timed["host_profiles"]),
                  affinity=timed["natural"][-1]["rank_affinity"]["host_workers"])
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print("FLAGOS_DECODE_COMPAT_COMPLETE", times, parity, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
