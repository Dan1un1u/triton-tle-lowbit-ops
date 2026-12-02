"""Verify per-page P layout with the same score-ready schedule and FP32 exponent."""
import argparse
import json
from pathlib import Path

import verify_k_scale as fixture
from verify_probability import rounded_reference


ROOT = Path("/result")
OBJECTS = {"strided": Path("/page-ready-bin/per-page.o"), "contiguous": ROOT / "contiguous.o"}
fixture.OBJECTS = OBJECTS


def reference(data, table, folded, arm):
    scores, p, den, num = rounded_reference(data, table, folded)
    if arm == "contiguous":
        p = p.reshape(2, 128, 2, 128).transpose(1, 2).contiguous().reshape_as(p)
    return scores, p, den, num


def native():
    result = {}
    for arm in OBJECTS:
        def expected(data, table, folded):
            return reference(data, table, folded, arm)
        fixture.reference = expected
        result[arm] = {}
        for case in ("dense", "missing"):
            row = fixture.run(arm, case, check=True)
            for field in ("scores", "probability"):
                match = row["outputs"][field]
                assert match["exact"] == match["elements"] == 65536, (arm, case, field, match)
            result[arm][case] = row
    (ROOT / "p_layout_native.json").write_text(json.dumps(result, indent=2) + "\n")


def trace():
    result = {"native": json.loads((ROOT / "p_layout_native.json").read_text()), "simulation": {}}
    for arm, binary in OBJECTS.items():
        log = (ROOT / arm / "simulation.log").read_text()
        assert f"FLAGOS_K_SCALE_BINARY {arm} dense {fixture.digest(binary)}" in log
        row = {}
        for core in ("cubecore0", "veccore0", "veccore1"):
            path, = (ROOT / arm / "simulation").rglob(f"core0.{core}/trace.json")
            events = fixture.read_trace(path)
            moves = [ev for ev in events if ev["pipe"] in ("MTE2", "MTE3") and "MOV_SRC_TO_DST" in ev["name"]]
            row[core] = {
                "span_us": max(ev["ts"] + ev["dur"] for ev in events) - min(ev["ts"] for ev in events),
                "mte2_us": sum(ev["dur"] for ev in moves if ev["pipe"] == "MTE2"),
                "mte3_us": sum(ev["dur"] for ev in moves if ev["pipe"] == "MTE3"),
                "mte3_count": sum(ev["pipe"] == "MTE3" for ev in moves),
                "wait_for_p_us": sum(ev["dur"] for ev in fixture.flags(events, "WAIT_FLAG_DEV", {8, 11})),
                "trace_sha256": fixture.digest(path),
            }
        result["simulation"][arm] = row
        print("FLAGOS_P_LAYOUT", arm, row, flush=True)
    (ROOT / "p_layout_report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("native", "replay", "trace"))
    cli.add_argument("arm", nargs="?", choices=tuple(OBJECTS))
    args = cli.parse_args()
    if args.action == "native":
        native()
    elif args.action == "trace":
        trace()
    else:
        fixture.run(args.arm, "dense", check=False)
