"""Verify independent replay of a named K640 recipe from a clean research commit.

This check is intentionally restricted to unmodified numerical programs.
New numerical candidates use fixed_report, the PyTorch audit and the QA suite.
The traced samples describe a wave on SDNN unit 0, never an entire launch.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import re
import math
from pathlib import Path
from statistics import median

from evidence import read
from fixed_report import check_record
from replay_case import PLANS

TAIL = ("144", "191")
ACTIVITY = ("mac", "ew", "ds", "dmai", "dmao", "rs")
PAIR = {"mac_ew_overlap": ("mac", "ew"), "mac_ds_overlap": ("mac", "ds"),
        "mac_dmai_overlap": ("mac", "dmai"), "dmao_overlap_mac": ("mac", "dmao")}


def load(folder):
    record = read(folder / "boundary.json")
    for k, value in read(folder / "fixed.json").items():
        assert record[k] == value, k
    return dict(recipe=read(folder / "case.json"), **record)


def waves(w):
    assert w["launches"] == 12
    u = w["traced_units"]["0"]
    data = u["samples"]
    assert 4 <= u["rounds"] == len(data) <= 12
    assert len(set(t["index"] for t in data)) == len(data)
    for t in data:
        wall = t["wall_us"]
        assert math.isfinite(wall) and wall > 0
        for k in ACTIVITY:
            assert 0 <= t[k] <= wall + 1.e-3
        for k, (a, b) in PAIR.items():
            overlap = t[k]
            assert -1.e-3 <= overlap <= min(t[a], t[b]) + 1.e-3
            assert t[a] + t[b] - overlap <= wall + 1.e-3
    for k in ("wall_us", *ACTIVITY, *PAIR, "last_retire_lag_us", "dmao_uncovered"):
        assert math.isclose(u["medians"][k], median(t[k] for t in data), abs_tol=1.e-6)
    return u["medians"]


def marked_loops(path, asm):
    """Read XCC's loop comments. Never infer dynamic counts from this table."""
    data = path.read_bytes()
    assert sha256(data).hexdigest() == asm["asm_sha"]
    blocks = {}
    block = None
    loop = "-"
    for no, line in enumerate(data.decode().splitlines(), 1):
        m = re.match(r"^\.LBB0_(\d+):|^# %bb\.(\d+):", line)
        if m:
            block = m[1] or m[2]
            loop = "-"
        if "Loop Header" in line or "in Loop: Header" in line:
            assert "Depth=1" in line and block is not None
            loop = block if "Loop Header" in line else re.search(r"Header=BB0_(\d+)", line)[1]
        plain = line.split("#")[0].strip()
        if not plain or plain.startswith(".") or plain.endswith(":"):
            continue
        token = plain.split()[0]
        if not re.fullmatch(r"[a-z0-9_.]+", token):
            continue
        ops = blocks.setdefault(loop, {"instructions": 0, "marked": [], "matrix": {},
                                       "dsmul": 0, "sync": 0})
        ops["instructions"] += 1
        ops["sync"] += token in ("xwait", "xfence")
        ops["dsmul"] += token == "dsmul"
        if token in ("mm", "mm_acc"):
            name = token + "(" + plain.split(",")[-1].strip() + ")"
            ops["matrix"][name] = ops["matrix"].get(name, 0) + 1
        mark = re.search(r"(\d+)-byte Folded (Reload|Spill)", line)
        if mark:
            ops["marked"].append([no, token, int(mark[1]), mark[2]])
    return blocks


def check_loops(blocks, asm):
    assert sum(x["instructions"] for x in blocks.values()) == sum(asm["static_sites"].values())
    matrix = Counter()
    marks = Counter()
    lines = set()
    for loop, block in blocks.items():
        assert loop == "-" or loop.isdigit()
        matrix.update(block["matrix"])
        for line, opcode, width, kind in block["marked"]:
            assert line not in lines and width > 0 and opcode in asm["static_sites"]
            assert kind in ("Reload", "Spill")
            marks[kind] += 1
            lines.add(line)
    assert matrix == asm["matrix_sites"]
    assert marks["Reload"] == asm["folded_reload_sites"]
    assert marks["Spill"] == asm["folded_spill_sites"]
    assert sum(x["dsmul"] for x in blocks.values()) == asm["static_sites"]["dsmul"]
    assert sum(x["sync"] for x in blocks.values()) == sum(asm["static_sites"].get(k, 0)
                                                          for k in ("xwait", "xfence"))


def audit(e):
    a, b = e["pinned"], e["current"]
    name = a["recipe"]["case"]
    ref = check_record(name, a, a["formal"])
    now = check_record(name, b, ref)
    expected, options = PLANS[name]
    assert a["recipe"]["commit"] == expected and b["recipe"]["commit"] != expected
    for item in (a, b):
        assert item["recipe"]["board"] == ref["board"]
        assert item["recipe"]["case"] == name and item["recipe"]["options"] == options
    assert a["recipe"]["modified"] == b["recipe"]["modified"]
    for key in ("k640", "early_sha", "pv_dispatch"):
        assert now[key] == ref[key]
    asm = e["assembly"]
    assert asm["binary_sha"] == now["k640"] and asm["exact_xpubin_rebuild"]
    for mode in ("mm(44)", "mm_acc(12)", "mm_acc(5)"):
        assert asm["matrix_sites"][mode] > 0
    check_loops(e["loops"], asm)
    for pos in TAIL:
        for key in ("candidate_fallback_tiles", "comparison", "verified_full_writes"):
            assert a["tail"][pos][key] == b["tail"][pos][key]
        run = e["clocked"][pos]
        assert run["hashes"]["production"] == now["k640"]
        assert set(run["equal"]) == {"out", "peak", "mass", "guard"}
        assert all(run["equal"].values())
        for result in run["timing"].values():
            sample = result["samples_ms"]
            assert sample and all(math.isfinite(s) and s > 0 for s in sample)
            assert math.isclose(median(sample), result["ms"], rel_tol=1.e-6)
        for mode in ("paired", "single"):
            waves(e["waves"][pos][mode])
    return now


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("pinned", type=Path)
    p.add_argument("current", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    assert __debug__
    run = args.current / "run"
    e = dict(pinned=load(args.pinned), current=load(args.current),
             assembly=read(run / "assembly.json")["main"],
             clocked=read(run / "roles-fenced.json"),
             waves={t: read(run / f"waves-{t}.json") for t in TAIL})
    e["loops"] = marked_loops(run / "p800_history_640_depth3.s", e["assembly"])
    verified = audit(e)
    print(verified["k640"], verified["medians"])
    args.output.write_bytes((json.dumps(e, separators=(",", ":"), allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
