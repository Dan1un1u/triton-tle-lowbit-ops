"""Launch the isolated routing overhead benchmark with the protected board checks."""

from pathlib import Path
import argparse
import json
import shutil
import subprocess

import screen

HERE = Path(__file__).resolve().parent


def launch(board, anchor, build):
    run = screen.run
    p = anchor / run.REPLAY
    rec = json.loads((p / "report.json").read_bytes())
    assert (
        rec["completed"]
        and rec["config"]["board"] == board
        and rec["config"]["private"]
    )
    root = screen.folder(anchor)
    (root / run.BUILD).symlink_to(anchor / run.BUILD, target_is_directory=True)
    target = root / run.REPLAY / "input"
    shutil.copytree(p / "input", target)
    expected = [
        x.split()[0] for x in (build / "restore.sha256").read_text().splitlines()
    ]
    assert expected == [
        run.digest(HERE / "route_fast.cce"),
        run.digest(build / "route_fast.o"),
    ]
    shutil.copyfile(build / "route_fast.o", target / "route_fast.o")
    for name in (
        "route_fast.cce",
        "route_fast.py",
        "route_math.py",
        "route_tiles.py",
        "mini_route.py",
    ):
        shutil.copyfile(HERE / name, target / name)
    run.replace(
        target / "run-replay.sh", "/variant/sweep_device.py", "/variant/mini_route.py"
    )
    print("REPLAY", root, flush=True)
    subprocess.run(["bash", str(target / "run-replay.sh"), str(root)], check=True)
    path = target.parent / "report.json"
    data = json.loads(path.read_bytes())
    assert (
        data["completed"] and data["board"] == board and data["binary"] == expected[1]
    )
    assert data["source"] == {n: run.digest(HERE / n) for n in data["source"]}
    print(
        "MEDIANS",
        {k: round(v["median_us"], 3) for k, v in data["times"].items()},
        flush=True,
    )
    print("RESULT", path, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("anchor", type=Path)
    cli.add_argument("build", type=Path)
    cli.add_argument("--board", type=int, required=True)
    args = cli.parse_args()
    launch(args.board, args.anchor, args.build)
