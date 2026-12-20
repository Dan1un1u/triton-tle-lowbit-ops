"""Audit history shifts with the same D3 controls in both single and real-layer replay."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import reduction_audit as guards
import summarize
import threshold_replay
from matched_fast import D3_CENTER, PINS

BASE = Path(__file__).resolve().parent
PANEL = BASE / "diagnostics" / "phase"
PINS3 = {"three": PINS["three"], **threshold_replay.EXTRA}
MODES = tuple(PINS3)


def single(graph, reference):
    runs = {}
    for label, g, f in zip(MODES, graph, reference, strict=True):
        report = guards.read(g)
        brief = summarize.standalone(report)
        refs = guards.read(f)
        assert len(refs) == 2 and {v["rank"] for v in refs} == {0, 1}
        rows = []
        for i in range(2):
            c = next(w for w in refs if w["rank"] == i)
            r = report["ranks"][str(i)]
            assert c["ctx"] == 32768 and c["rows"] == 8192
            assert len(c["heads"]) == 16
            assert all(t["pv8/contract"]["count"] == 8192 for t in c["heads"].values())
            rows.append({
                "input": r["sha256"],
                "times": r["times"],
                "ready": r["ready"],
                "checks": c["metrics"],
                "repeat": r["stats"]["pv8"]["repeat"],
                "recover": r["recovered"],
                "future": r["future"],
                "guards": {t: r[t]["pv8"] for t in guards.TAGS},
                "profile": brief["ranks"][str(i)].get("profiles"),
            })
        runs[label] = dict(
            graph=guards.digest(g),
            cpu=guards.digest(f),
            kernels=report["sha256"],
            settings=report["config"],
            rank=rows,
        )
    return runs


def test(runs):
    assert tuple(runs) == MODES
    result = {}
    for label, group in runs.items():
        assert group["kernels"] == {"s8": summarize.S8, "pv8": PINS3[label]}
        assert len(group["graph"]) == len(group["cpu"]) == 64
        s = group["settings"]
        assert s == runs["three"]["settings"]
        assert s["center_sha256"] == D3_CENTER and s["board"] == 6
        assert s["rounds"] == 60 and not s["mid"] and s["guard_test"] and s["future_check"]
        assert s["profile"] == ["s8", "pv8"] and s["ranks"] == [0, 1]
        assert len(group["rank"]) == 2
        out = []
        for i, z in enumerate(group["rank"]):
            assert z["input"] == guards.INPUTS[i] and z["repeat"] and z["recover"]
            assert [t["cut"] for t in z["future"]] == list(guards.POS)
            for y in z["future"]:
                assert y["checked"] == y["cut"] * 16 * 128
                assert y["visible_changes"] == 0 and y["later_changes"] > 0
            for t, expected in zip(guards.TAGS, (0, 128, 64), strict=True):
                r = z["guards"][t]
                assert r["reference"] == "s8" and r["rejects"] == expected
                assert r["rejection_exact"] and not r["flag_diff"]
            a = z["checks"]
            assert all(t["count"] == 8192 * 16 for t in a.values())
            assert math.isclose(a["pv8/s8"]["l2"], z["guards"]["normal"]["error"]["l2"], rel_tol=1e-5)
            row = {k: a["pv8/" + k]["l2"] for k in ("contract", "s8", "float_pv")}
            for column in ("times", "ready"):
                y = z[column]
                assert all(len(v) == 60 for v in y.values())
                assert all(math.isfinite(r) and r > 0 for v in y.values() for r in v)
                row[column] = summarize.pair(y["s8"], y["pv8"])
            if i == 0:
                prof = z["profile"]["pv8"]["direct"]
                for key in ("Duration", "aiv_vec_time", "aiv_scalar_time", "aic_mac_time"):
                    row[key] = prof[key + "(us)"] * 1e-3
            out.append(row)
        result[label] = out
    return result


def panel(folder):
    # Verify the seven binaries, both layouts, all captures and the three
    # original control hashes using the same generated scripts as on the host.
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp) / "phase"
        threshold_replay.stage(d)
        p = subprocess.check_output(
            [sys.executable, "-B", str(d / "boundary_audit.py"), "--root", str(folder)]
        )
        result = json.loads(p)
    counts = {"key3": 0, "page3": 0}
    for name in ("archive", "articles", "incident", "peak"):
        whole = guards.read(folder / (name + ".json"))
        for r in whole["records"]:
            base = r["measures"]["three"]
            for mode in counts:
                newer = r["measures"][mode]
                assert newer["flags"] == base["flags"] and newer["rejects"] == base["rejects"]
                counts[mode] += int(newer["l2"] < base["l2"])
    result["better_vs_three"] = counts
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=PANEL)
    cli.add_argument("--graph", type=Path, nargs=3)
    cli.add_argument("--cpu", type=Path, nargs=3)
    cli.add_argument("--single-only", action="store_true")
    args = cli.parse_args()
    path = args.folder / "second_layer.json"
    if args.graph or args.cpu:
        if not args.graph or not args.cpu:
            cli.error("Need both graph and reference inputs")
        records = single(args.graph, args.cpu)
        test(records)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(records, indent=2, allow_nan=False) + "\n")
    answer = {"solo": test(guards.read(path))}
    if not args.single_only:
        answer["replay"] = panel(args.folder.resolve(strict=True))
    print(json.dumps(answer, allow_nan=False))
