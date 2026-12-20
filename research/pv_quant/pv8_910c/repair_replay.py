"""Use the existing full-boundary fixture with an unchanged PV implementation.

Only the output-repair partition after test and packed-key staging is swept.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import boundary
from run import HERE, digest, replace


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("three", "six", "probe", "panel"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--board", type=int, choices=range(8), required=True)
    cli.add_argument("--rounds", type=int, default=12)
    cli.add_argument("--spans", type=int, nargs="+", default=[32, 8, 2, 1])
    a = cli.parse_args()
    assert a.spans[0] == 32 and set(a.spans) <= {32, 16, 8, 4, 2, 1}
    assert len(set(a.spans)) == len(a.spans) and len(a.spans) >= 2
    assert 1 <= a.rounds <= 100 and a.rounds % len(a.spans) == 0
    a.layers = 48
    root, sh = boundary.stage_run(a)
    stage = sh.parent
    spec = stage / "sweep.json"
    cfg = json.loads(spec.read_bytes())
    src = {}
    for py in ("guard_workers.py", "repair_device.py"):
        shutil.copyfile(HERE / py, stage / py)
        src[py] = digest(stage / py)
    cfg.update(repair=src, spans=a.spans, replay=digest(HERE / "repair_replay.py"))
    spec.write_text(json.dumps(cfg), encoding="utf8")
    replace(sh, "/variant/boundary_device.py", "/variant/repair_device.py")
    print("REPLAY", root, flush=True)
    subprocess.run(["bash", str(sh), str(root)], check=True)
    report = stage.parent / "report.json"
    final = json.loads(report.read_bytes())
    assert final["completed"] and len(final["records"]) == 4
    print("RESULT", report, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertion checks enabled")
    main()
