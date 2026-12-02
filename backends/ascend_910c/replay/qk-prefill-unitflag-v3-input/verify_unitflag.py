"""Compare paired 910C writeback and MMAD timestamps for all eight QK tiles."""
import argparse
import json
from pathlib import Path

import verify_k_scale as fixture

ROOT = Path("/result")
ARMS = ("staged", "row-major", "unitflag")
OBJECTS = {"staged": Path("/staged/staged_k_scale.o"),
           "row-major": ROOT / "row-major.o", "unitflag": ROOT / "unitflag.o"}
fixture.OBJECTS = OBJECTS


def intervals(arm):
    path, = (ROOT / arm / "simulation").rglob("core0.cubecore0/trace.json")
    rows = fixture.read_trace(path)
    qk = [r for r in rows if r["name"] == "MMAD" and "dtype:S8" in r["args"]["detail"]]
    writebacks = [r for r in rows if r["name"] == "FIX_L0C_TO_DST"]
    assert len(qk) == 8 and len(writebacks) == 9, (len(qk), len(writebacks))
    # The final L0C-to-GM write is the carried FP32 PV numerator.
    writeback = writebacks[:8]
    assert all("=0x80000000080," not in r["args"]["detail"] for r in writeback)
    assert "=0x80000000080," in writebacks[8]["args"]["detail"]
    tiles = []
    for m, f in zip(qk, writeback):
        stop_m, stop_f = m["ts"] + m["dur"], f["ts"] + f["dur"]
        tiles.append({
            "mmad_us": m["dur"], "fixpipe_us": f["dur"],
            "fix_start_minus_m_start_us": f["ts"] - m["ts"],
            "overlap_us": max(0, min(stop_m, stop_f) - max(m["ts"], f["ts"])),
            "mmad_operand": m["args"]["detail"], "fix_operand": f["args"]["detail"],
        })
    return tiles


def trace():
    report = {}
    for arm in ARMS:
        binary_sha = fixture.digest(OBJECTS[arm])
        simlog = (ROOT / arm / "simulation.log").read_text()
        assert f"FLAGOS_K_SCALE_BINARY {arm} dense {binary_sha}" in simlog
        tiles = intervals(arm)
        report[arm] = {
            "binary_sha256": binary_sha,
            "tiles": tiles,
            "overlap_total_us": sum(t["overlap_us"] for t in tiles),
            "trace": fixture.summarize_trace(arm),
        }
        print("FLAGOS_UNITFLAG_TRACE", arm, report[arm]["overlap_total_us"],
              sum(report[arm]["trace"]["cubecore0"]["wait_for_p_us"]), flush=True)
    (ROOT / "unitflag_trace.json").write_text(json.dumps(report, indent=2) + "\n")


def native():
    trace = json.loads((ROOT / "unitflag_trace.json").read_text())
    outputs = {}
    for arm in ARMS:
        assert fixture.digest(OBJECTS[arm]) == trace[arm]["binary_sha256"], arm
        outputs[arm] = {}
        for case in ("dense", "missing"):
            result = fixture.run(arm, case, check=True)
            scores = result["outputs"]["scores"]
            assert scores["exact"] == scores["elements"], (arm, case, scores)
            outputs[arm][case] = result
    report = {"native": outputs,
              "lowering": json.loads((ROOT / "unitflag_ir.json").read_text()),
              "simulation": trace}
    (ROOT / "unitflag_tile_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "trace", "native"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    if args.action == "replay":
        fixture.run(args.arm, "dense", check=False)
    elif args.action == "trace":
        trace()
    else:
        native()
