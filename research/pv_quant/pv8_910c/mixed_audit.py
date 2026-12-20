"""Build and audit the optional static per-layer PV dispatch experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pack_results as pack
from audit import check_layers, check_model, check_tasks, rows
from mixed_depth import ROOT, depth, expected, plan
from run import digest

FOLDER = ROOT / "mixed"


def verify(folder):
    z = pack.read(folder / "run.json")
    rule = plan()
    assert z["depth_policy"] == rule
    assert z["binaries"]["pv8_16"] == rule["digests"]["mid"]
    assert z["binaries"]["pv8_32"] == rule["digests"]["long"]
    assert z["binaries"]["pv8_three"] == rule["digests"]["short"]
    assert (
        z["graph"] == "FULL_DECODE_ONLY"
        and z["host"] == "arg_cache"
        and z["swiglu"] == "pipe8"
    )
    assert (
        z["outer"] == 32768 and z["inner_query"] == 8192 and z["output_tokens"] == 128
    )
    assert z["tp"] == 2 and z["dies"] == [2 * z["board"], 2 * z["board"] + 1]
    assert z["tables"] == {f.name: digest(f) for f in folder.glob("*.csv*")}
    checked = {"full": check_model(folder, z)}
    dispatch = rows(folder / "dispatch.csv")
    assert len(dispatch) == 16 * 2 * 144
    seen = set()
    for row in dispatch:
        i, r, c, l = (int(row[key]) for key in ("pair", "rank", "context", "layer"))
        assert 0 <= i < 16 and r in (0, 1) and 0 <= l < 48 and c in pack.CTX
        seen.add((i, r, c, l))
        p = depth(l, c, rule)
        assert p == int(row["pages"])
        assert (
            row["sha256"]
            == rule["digests"]["mid" if c == 16384 else ("long" if p == 6 else "short")]
        )
    assert len(dispatch) == len(seen)
    if "link" in z:
        assert z["link"]["cases"] == {str(c): 96 for c in pack.CTX}
        assert (
            z["link"]["selections"] == {"mid": 96, "tail": 48, "three": 144}
            and not z["link"]["mismatches"]
        )
        for rec in rows(folder / "layers.csv"):
            assert depth(int(rec["layer"]), int(rec["context"]), rule) == int(
                rec["depth"]
            )
        checked["layers"] = check_layers(folder)
    if "benchmark" in z:
        checked["tasks"] = check_tasks(folder, z)
    return checked


def build(a):
    timing = pack.read(a.timing)
    cfg = timing["pv"]
    assert cfg["depth_policy"] == plan()
    a.out.mkdir(parents=True, exist_ok=True)
    assert not (a.out / "run.json").exists()
    out = pack.full_model(timing, a)
    # The SSH text collector may append a final line break.
    out["timing_json_lf"] = hashlib.sha256(
        a.timing.read_bytes().rstrip(b"\r\n") + b"\n"
    ).hexdigest()
    out["depth_policy"] = cfg["depth_policy"]
    out["binaries"]["pv8_three"] = cfg["three_sha"]
    trace = []
    for i, pair in enumerate(timing["samples"]):
        for worker in pair["int8"]["pv_workers"]:
            for l, c, h in worker["hits"]:
                assert h == expected(cfg, l, c)
                trace.append(
                    {
                        "pair": i,
                        "rank": worker["rank"],
                        "layer": l,
                        "context": c,
                        "pages": depth(l, c, out["depth_policy"]),
                        "sha256": h,
                    }
                )
    pack.save(a.out, "dispatch.csv", trace)
    files = pack.bins(timing)
    if a.natural:
        pack.aligned(a, out, files)
    if a.tasks:
        pack.tasks(a, out, files)
    if a.repeat_tasks:
        assert (
            a.tasks
            and a.repeat_bf16
            and a.repeat_bf16 != a.bf16
            and not (set(a.tasks) & set(a.repeat_tasks))
        )
        repeat = argparse.Namespace(**vars(a))
        repeat.bf16, repeat.tasks = a.repeat_bf16, a.repeat_tasks
        meta = dict(out)
        pack.tasks(repeat, meta, files, repeat=True)
        assert (
            meta["bf16"]["checkpoint_index_sha256"]
            == out["bf16"]["checkpoint_index_sha256"]
        )
        assert meta["benchmark"] == out["benchmark"]
        out["bf16_repeat"] = meta["bf16"]
    out["tables"] = {f.name: digest(f) for f in sorted(a.out.glob("*.csv*"))}
    (a.out / "run.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def control_checks(folder=FOLDER, retry=ROOT / "retry"):
    # Historical diagnostics, never silently pool a failed run with two reruns.
    proof = pack.read(folder / "control_checks.json")
    assert proof["schema"] == 1 and len(proof["runs"]) == 3
    first, second, third = proof["runs"]
    assert (
        first["exit"] != 0
        and first["samples"] == 0
        and first["order"] == ["shadow", "frozen-audit"]
    )
    assert len(first["checks"]) == 6 and len(first["asserts"]) == 1
    failures = [c for c in first["checks"] if c["fixpipe_order"] >= 0.01]
    assert len(failures) == 1
    loss = failures[0]
    assert loss["rank"] == 1 and loss["layer"] == 47 and loss["arm"] == "frozen-audit"
    assert loss["projection"] == 0 and loss["scale_mismatch"] == 0
    results = []
    for obj, d in ((second, folder), (third, retry)):
        z = pack.read(d / "run.json")
        assert obj["sha256"] == z["timing_json_lf"]
        assert obj["samples"] == 16 and obj["exit"] == 0 and not obj["asserts"]
        assert obj["worker_sha"] == first["worker_sha"]
        assert z["input_sha256"] == obj["input_sha"] == first["input_sha"]
        assert z["board"] == obj["board"] == first["board"]
        assert obj["digests"] == first["digests"] == plan()["digests"]
        assert len(obj["checks"]) == 12
        assert {(c["arm"], c["rank"], c["layer"]) for c in obj["checks"]} == {
            (arm + "-audit", r, l)
            for arm in ("frozen", "int8")
            for r in (0, 1)
            for l in (0, 2, 47)
        }
        assert max(max(c["output"], c["fixpipe_order"]) for c in obj["checks"]) < 0.01
        for arm in ("frozen", "int8"):
            full = obj[arm + "_full"]
            assert len(full) == 4 and all(c[2] == 262144 and c[3] < 0.01 for c in full)
        results.append(
            {
                "sampled": max(c["fixpipe_order"] for c in obj["checks"]),
                "full": max(
                    c[3] for key in ("frozen_full", "int8_full") for c in obj[key]
                ),
            }
        )
    return {"failed": loss, "reruns": results, "second_timing": verify(retry)["full"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--controls",
        action="store_true",
        help="Check the archived failed attempt and both reruns",
    )
    p.add_argument("--out", type=Path, default=FOLDER)
    for name in (
        "timing",
        "natural",
        "link",
        "panel-mid",
        "panel-tail",
        "panel-three",
        "ref-mid",
        "ref-tail",
        "ref-three",
        "manifest",
        "bf16",
        "repeat-bf16",
    ):
        p.add_argument("--" + name, type=Path)
    for name in ("tasks", "repeat-tasks"):
        p.add_argument("--" + name, type=Path, nargs=7)
    a = p.parse_args()
    if a.timing:
        build(a)
    data = verify(a.out)
    if a.controls:
        data["controls"] = control_checks(a.out)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
