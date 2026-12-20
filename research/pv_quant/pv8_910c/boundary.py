"""Replay 32K attention with one real 8K update at every layer and both ranks.

Reuses the archived 910C worker and compiled binaries in a new private directory.
Input is a --capture --raw --float-qk --all-q C8 run. No model text is exported.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from matched_fast import ABI, D3_CENTER, D6_CENTER, PINS, SWEEP, copy_checked
from mixed_depth import plan
from run import BUILD, HERE, REPLAY, REPORTS, digest, inputs, replace


def stage_run(a):
    panel = a.panel.resolve(strict=True)
    if (
        not re.fullmatch(r"[/A-Za-z0-9_.-]+", str(panel))
        or REPORTS not in panel.parents
    ):
        raise ValueError("Expected a private local C8 capture")
    for rank in (0, 1):
        for layer in range(a.layers):
            for name in (
                f"cache-{layer}",
                f"value-{layer}",
                f"key-{layer}",
                f"rows-{layer}-32768",
            ):
                path = panel / f"pv-r{rank}" / (name + ".pt")
                assert path.is_file() and panel in path.resolve().parents
    parent = panel / "c8-result.json"
    assert parent.is_file()
    record = json.loads(parent.read_bytes())
    cfg = record["config"]
    assert (panel / "arm-exit-status").read_text().strip() == "0"
    assert record["shadow_only"] and record["pv"]["all_q"] and record["pv"]["raw"]
    assert sorted(
        (w["rank"], len(w["hits"]), len(w["checks"])) for w in record["pv_shadow"]
    ) == [(0, 144, 144), (1, 144, 144)]
    assert record["physical_board"] == a.board
    assert record["physical_devices"] == [a.board * 2, a.board * 2 + 1]
    assert cfg["graph"] == "FULL_DECODE_ONLY" and cfg["input_tokens"] == 32768
    policy = plan()
    bank = {"probe": a.probe, "three": a.three, "pv8": a.six}
    for name, work in bank.items():
        folder = work.resolve(strict=True)
        assert folder.parent == REPORTS and folder.name.startswith(
            "quant-attention-resume-pv-"
        )
        assert digest(folder / REPLAY / "input" / "c8_paged_int8_pv_runtime.py") == ABI
        assert digest(folder / BUILD / "paged-int8-pv.o") == PINS[name]
    root, stage = inputs(a.board, False, False)
    assert digest(stage / "c8_paged_int8_pv_runtime.py") == ABI
    for name, work in bank.items():
        copy_checked(
            work / BUILD / "paged-int8-pv.o", stage / (name + ".o"), PINS[name]
        )
    copy_checked(
        a.three / REPLAY / "input" / "center_runtime.py",
        stage / "center_d3.py",
        D3_CENTER,
    )
    copy_checked(HERE / "center_runtime.py", stage / "center_runtime.py", D6_CENTER)
    copy_checked(HERE / "sweep_device.py", stage / "sweep_device.py", SWEEP)
    for name in ("boundary_device.py", "contract.py"):
        shutil.copyfile(HERE / name, stage / name)
    sh = stage / "run-replay.sh"
    mount = '-v "$input:/variant:ro"'
    replace(sh, mount, f'-v "{panel}:/live:ro" ' + mount)
    replace(sh, "/variant/bench_c8_paged_int8_pv.py", "/variant/boundary_device.py")
    spec = {
        "board": a.board,
        "mid": False,
        "wide": False,
        "names": list(PINS),
        "rounds": a.rounds,
        "layers": a.layers,
        "capture": digest(parent),
        "policy": policy,
        "driver": digest(HERE / "boundary.py"),
        "device": digest(stage / "boundary_device.py"),
        "binaries": PINS,
        "depth_offsets": [D3_CENTER, D6_CENTER],
        "abi": ABI,
        "base_worker": SWEEP,
    }
    (stage / "sweep.json").write_text(json.dumps(spec), encoding="utf8")
    return root, sh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("three", "six", "probe", "panel"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--board", type=int, choices=range(8), required=True)
    parser.add_argument("--rounds", type=int, choices=range(5, 101, 5), default=20)
    parser.add_argument("--layers", type=int, choices=(1, 48), default=48)
    args = parser.parse_args()
    root, sh = stage_run(args)
    print("REPLAY", root, flush=True)
    subprocess.run(["bash", str(sh), str(root)], check=True)
    path = sh.parent.parent / "report.json"
    final = json.loads(path.read_bytes())
    assert final["completed"] and len(final["records"]) == args.layers * 2
    print("RESULT", path, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all checks")
    main()
