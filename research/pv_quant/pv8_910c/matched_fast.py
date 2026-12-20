"""Time five Attention graphs with rotated ordering on the same 910C die.

Use the exact performance-only fixed multiplier probe, two protected variants,
frozen C8 and CANN FP16. Everything is staged under a fresh replay directory.
The old probe is never used to generate tokens.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from run import BUILD, HERE, REPLAY, REPORTS, digest, inputs, replace

PINS = {
    "probe": "792c8a8ad9539e7121374d81dbb656978c237cd6fc257108d98f6597aa52fa2a",
    "three": "708298c3f87e1e0b474f6728c2a16288c381630dda2a0ee9627f383220f4ee80",
    "pv8": "248220f969cf996504eb10f2655fb3008ecf751112c8b04b8bd92bdb6495c9f5",
}
ABI = "4574eb8018e57d0f29212cbe4ab3edc44710c140e0b85500816a05ea29d53a4a"
SWEEP = "e275b9427dda9318d62987ad903e310676d6cb27de585c67a3699049ee7952d1"
D3_CENTER = "026c6ffd892919f9c05f8d6306bbbaf2512969cddd7207fd1ee11239f0cb823a"
D6_CENTER = "de05e9a8645cf6699fa7344253dfb2def9678e4228eb01656cc3133d8ab5b914"


def copy_checked(path, dest, h):
    if digest(path) != h:
        raise ValueError(f"Unexpected pinned input {path}")
    shutil.copyfile(path, dest)
    assert digest(dest) == h


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "three", "six"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--board", required=True, type=int, choices=range(8))
    p.add_argument("--rounds", default=60, type=int, choices=range(5, 201, 5))
    a = p.parse_args()
    bank = {"probe": a.probe, "three": a.three, "pv8": a.six}
    for name, folder in bank.items():
        folder = folder.resolve(strict=True)
        assert folder.parent == REPORTS and folder.name.startswith(
            "quant-attention-resume-pv-"
        )
        assert digest(folder / REPLAY / "input" / "c8_paged_int8_pv_runtime.py") == ABI
        assert digest(folder / BUILD / "paged-int8-pv.o") == PINS[name]
    root, stage = inputs(a.board, False, False)
    assert digest(stage / "c8_paged_int8_pv_runtime.py") == ABI
    for name, folder in bank.items():
        copy_checked(
            folder / BUILD / "paged-int8-pv.o", stage / (name + ".o"), PINS[name]
        )
    copy_checked(
        a.three / REPLAY / "input" / "center_runtime.py",
        stage / "center_d3.py",
        D3_CENTER,
    )
    copy_checked(HERE / "center_runtime.py", stage / "center_runtime.py", D6_CENTER)
    shutil.copyfile(HERE / "contract.py", stage / "contract.py")
    worker = stage / "sweep_device.py"
    copy_checked(HERE / "sweep_device.py", worker, SWEEP)
    replace(
        worker,
        '        if name in CFG["names"]:\n            from center_runtime import Center\n\n            assert name == "pv8"',
        """        if name == "probe":
            shared.links[name] = PagedInt8PVLink(shared.links[name], cache[1], scales[1])
        elif name in CFG["names"]:
            if name == "three":
                from center_d3 import Center
            else:
                from center_runtime import Center
                assert name == "pv8" """.rstrip(),
    )
    replace(
        worker,
        "        captured[name] = capture(lambda name=name: complete(name, outputs[name]))",
        """        record["stats"][name]["output_sha"] = sha256(verified[name].view(torch.int16).numpy().tobytes()).hexdigest()
        captured[name] = capture(lambda name=name: complete(name, outputs[name]))""",
    )
    replace(
        worker,
        '    times = graph_samples(captured, CFG["rounds"])',
        """    times = graph_samples(captured, CFG["rounds"])
    for name in bins:
        row = record["stats"][name]
        row["update_exact"] = outputs[name].cpu().equal(verified[name])
        assert row["update_exact"] and row["rejects"] == 0
        full = verified[name].to(torch.float32)
        ref = verified[BASELINE].to(torch.float32)
        row["sq_error"] = float((full - ref).square().sum(dtype=torch.float64))
        row["sq_norm"] = float(ref.square().sum(dtype=torch.float64))
""".rstrip(),
    )
    launcher = stage / "run-replay.sh"
    replace(launcher, "/variant/bench_c8_paged_int8_pv.py", "/variant/sweep_device.py")
    cfg = {
        "board": a.board,
        "ranks": [0, 1],
        "mid": False,
        "wide": False,
        "names": list(PINS),
        "profile": [],
        "contexts": [24576, 32768],
        "future_check": False,
        "vendor": True,
        "ready": True,
        "export": False,
        "rounds": a.rounds,
    }
    (stage / "sweep.json").write_text(json.dumps(cfg))
    print("REPLAY", root, flush=True)
    subprocess.run(["bash", str(launcher), str(root)], check=True)
    report = json.loads((stage.parent / "report.json").read_text())
    assert report["completed"] and all(
        report["sha256"][n] == h for n, h in PINS.items()
    )
    print("RESULT", stage.parent / "report.json", flush=True)


if __name__ == "__main__":
    main()
