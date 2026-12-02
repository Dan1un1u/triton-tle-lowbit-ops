"""Compare real-device numerical results and page-ready events from the linked kernel."""
import argparse
import json
from pathlib import Path

import verify_k_scale as fixture
from verify_probability import rounded_reference


ROOT = Path("/result")
OBJECTS = {"baseline": Path("/precision/half_mul.o"), "per-page": ROOT / "per-page.o"}
fixture.OBJECTS = OBJECTS
fixture.reference = rounded_reference


def native():
    checked = {}
    for arm in OBJECTS:
        checked[arm] = {}
        for case in ("dense", "missing"):
            row = fixture.run(arm, case, check=True)
            outputs = row["outputs"]
            for label in ("scores", "probability"):
                info = outputs[label]
                assert info["exact"] == info["elements"] == 65536, (arm, case, label, info)
            checked[arm][case] = row
    (ROOT / "page_ready_native.json").write_text(json.dumps(checked, indent=2) + "\n")


def get_events(rows, op, ids):
    return sorted(fixture.flags(rows, op, ids), key=lambda row: row["ts"])


def end(row):
    return row["ts"] + row["dur"]


def traces():
    report = {"native": json.loads((ROOT / "page_ready_native.json").read_text()), "simulation": {}}
    n = fixture.PAIRS
    for arm, binary in OBJECTS.items():
        sha = fixture.digest(binary)
        assert f"FLAGOS_K_SCALE_BINARY {arm} dense {sha}" in (ROOT / arm / "simulation.log").read_text()
        timeline = {}
        for core in ("cubecore0", "veccore0", "veccore1"):
            path, = (ROOT / arm / "simulation").rglob(f"core0.{core}/trace.json")
            rows = fixture.read_trace(path)
            summary = {"trace_sha256": fixture.digest(path)}
            if core == "cubecore0":
                waits = get_events(rows, "WAIT_FLAG_DEV", {8, 11})
                second = get_events(rows, "SET_CROSS_CORE", {4, 5})
                first = get_events(rows, "SET_CROSS_CORE", {6, 7}) if arm == "per-page" else second
                assert len(first) == len(second) == len(waits) == n, (arm, core, first, second)
                summary.update(
                    wait_for_p_us=[row["dur"] for row in waits],
                    first_to_second_ready_us=[end(s) - end(f) for f, s in zip(first, second)],
                    second_ready_us=[end(row) for row in second],
                    span_us=max(map(end, rows)) - min(row["ts"] for row in rows),
                )
            else:
                second = get_events(rows, "WAIT_FLAG_DEV", {4, 5})
                first = get_events(rows, "WAIT_FLAG_DEV", {6, 7}) if arm == "per-page" else second
                done = get_events(rows, "SET_CROSS_CORE", {8, 11})
                assert len(first) == len(second) == len(done) == n, (arm, core)
                p_first, odd_wait = [], []
                for i, (start, stop) in enumerate(zip(first, done)):
                    exponent = [
                        row for row in rows
                        if row["name"].startswith("VEXP") and end(start) <= row["ts"] <= end(stop)
                    ]
                    assert exponent, (arm, core, i)
                    p_first.append(min(row["ts"] for row in exponent))
                    odd_wait.append(second[i]["dur"])
                summary.update(
                    first_exp_us=p_first,
                    first_wait_us=[row["dur"] for row in first],
                    second_wait_us=odd_wait,
                    probability_window_us=[end(stop) - end(start) for start, stop in zip(first, done)],
                    exp_to_second_ready_us=[
                        ready - start for start, ready in zip(p_first, timeline["cubecore0"]["second_ready_us"])
                    ],
                )
            timeline[core] = summary
        report["simulation"][arm] = timeline
        print("FLAGOS_PAGE_READY_TRACE", arm,
              sum(timeline["cubecore0"]["wait_for_p_us"]),
              timeline["veccore0"]["exp_to_second_ready_us"], flush=True)
    (ROOT / "page_ready_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("native", "replay", "trace"))
    parser.add_argument("arm", nargs="?", choices=tuple(OBJECTS))
    args = parser.parse_args()
    if args.action == "native":
        native()
    elif args.action == "trace":
        traces()
    else:
        fixture.run(args.arm, "dense", check=False)
