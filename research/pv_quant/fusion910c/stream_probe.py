"""Separate graph A/B of the Down scatter and final conversion on one die.

The candidate objects are confined to this replay. They are not substituted in
any inference checkpoint. Use identical source and target buffers across arms.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from statistics import median

from panel import paired

HERE = Path(__file__).resolve().parent
OBJECT = "b2cf8cb3048ecf0e1325ebcec24e495dab47b0ecd0660286627319bc538cad06"
REFERENCE = "2ad32a846d5ea8de34740c645bcfa83cf5c5c621709c4c2e942349ef3e389cda"
PEAK = ("route_scatter_peak", "local_peak", "dual_peak", "dual_peak4", "dual_peak8")
CAST = ("route_restore_4", "dual_restore4", "dual_restore2")
COUNT = 32768
SOURCES = (
    "route_stream.cce",
    "route_fast.cce",
    "route_fast.py",
    "stream_device.py",
    "route_math.py",
    "route_tiles.py",
)


def verify(sample):
    assert sample["binary"] == OBJECT and sample["original"] == REFERENCE
    assert set(sample["source"]) == set(SOURCES)
    assert sample["completed"] and sample["device_count"] == 1
    assert sample["rows"] == COUNT and sample["hidden"] == 2048
    assert sample["rounds"] == 120 and sample["synthetic"]
    assert set(sample["groups"]) == {"peak", "restore"}
    for key, names in (("peak", PEAK), ("restore", CAST)):
        record = sample["groups"][key]
        assert set(record["profiles"]) == set(names)
        assert set(record["ms"]) == set(names)
        assert len(record["checks"]) == 3
        for observed in record["checks"]:
            assert set(observed) == set(names) and not any(observed.values())
        for name in names:
            t = record["ms"][name]
            assert len(t) == sample["rounds"] and min(t) > 0
            stats = record["profiles"][name]
            assert stats["count"] == 3 and stats["median_counters"]["Duration(us)"] > 0


def summarize(sample):
    verify(sample)
    report = {}
    for key, names in (("peak", PEAK), ("restore", CAST)):
        row = sample["groups"][key]
        ref = row["ms"][names[0]]
        report[key] = {}
        for name in names:
            timings = row["ms"][name]
            report[key][name] = dict(
                median_us=1000 * median(timings), delta=paired(ref, timings)
            )
    return report


def launch(args):
    import screen

    run = screen.run
    anchor = args.anchor.resolve(strict=True)
    rec = json.loads((anchor / run.REPLAY / "report.json").read_bytes())
    assert rec["completed"] and rec["config"]["board"] == args.board
    assert rec["config"]["private"] and rec["config"]["standalone_context"]
    root = screen.folder(anchor)
    (root / run.BUILD).symlink_to(anchor / run.BUILD, target_is_directory=True)
    target = root / run.REPLAY / "input"
    shutil.copytree(anchor / run.REPLAY / "input", target)
    for name, build, file, wanted in (
        ("route_fast", args.control, "restore.sha256", REFERENCE),
        ("route_stream", args.trial, "stream.sha256", OBJECT),
    ):
        obj = build / (name + ".o")
        receipts = [s.split()[0] for s in (build / file).read_text().splitlines()]
        assert receipts == [run.digest(HERE / (name + ".cce")), run.digest(obj)]
        assert receipts[1] == wanted
        shutil.copyfile(obj, target / obj.name)
    for name in SOURCES:
        shutil.copyfile(HERE / name, target / name)
    run.replace(
        target / "run-replay.sh",
        "/variant/sweep_device.py",
        "/variant/stream_device.py",
    )
    (target / "stream-input.json").write_text(
        json.dumps(
            dict(
                reference=REFERENCE,
                candidate=OBJECT,
                peak=PEAK,
                restore=CAST,
                source={name: run.digest(HERE / name) for name in SOURCES},
            )
        )
    )
    print("REPLAY", root, flush=True)
    subprocess.run(["bash", str(target / "run-replay.sh"), str(root)], check=True)
    path = target.parent / "report.json"
    data = json.loads(path.read_bytes())
    assert data["board"] == args.board
    assert data["source"] == {name: run.digest(HERE / name) for name in SOURCES}
    data["paired"] = summarize(data)
    data["raw"] = run.digest(path)
    assert not args.save.exists()
    args.save.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    for name, stats in data["paired"].items():
        print(name, {k: round(v["median_us"], 3) for k, v in stats.items()})
    print("RESULT", path, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--anchor", type=Path, required=True)
    cli.add_argument("--control", type=Path, required=True)
    cli.add_argument("--trial", type=Path, required=True)
    cli.add_argument("--save", type=Path, required=True)
    cli.add_argument("--board", type=int, required=True, choices=range(8))
    launch(cli.parse_args())
