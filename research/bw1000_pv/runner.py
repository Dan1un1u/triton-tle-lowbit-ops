"""Start one isolated experiment using the locked BW1000 handoff container."""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPLAY = ROOT / "backends/hygon_bw1000/tools/replay.sh"
SHELL_HASH = "2c6d94cef8be461177563a1f0d0c50910ad842a4f7c85f0a6c8ba88f5b9a0c79"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def launch():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=Path, required=True, help="An idle /dev/dri/renderD* node")
    p.add_argument("--out", type=Path, required=True, help="New directory for this run")
    p.add_argument("--compiled", type=Path, help="Directory from compile action")
    p.add_argument("--inputs", type=Path, help="Read-only local inputs")
    p.add_argument("--capture-to", type=Path, help="New private directory for device-local captures")
    p.add_argument("--verified", type=Path, help="Single-op verification directory")
    p.add_argument(
        "action",
        choices=(
            "micro",
            "clocks",
            "pmc",
            "bounds",
            "expgrid",
            "stress",
            "windows",
            "ablate",
            "copy",
            "compile",
            "survey",
            "split",
            "sharing",
            "breakdown",
            "op",
            "model",
            "capture",
            "capturepv",
            "bf16",
            "native",
            "frozen",
            "stage",
        ),
    )
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert sha(REPLAY) == SHELL_HASH, "Re-audit launcher changes against b899412"
    out = a.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    script = REPLAY.read_text()
    if a.action == "compile":
        # No devices, card lock or model mounts while preparing the binary.
        import shutil

        out.mkdir(mode=0o700, parents=True)
        image = next(line.split("=", 1)[1] for line in script.splitlines() if line.startswith("image="))
        for name in ("build.sh", "pv_wave.hip"):
            shutil.copyfile(HERE / name, out / name)
        report = {
            "args": sys.argv[1:],
            "image": image,
            "source": {name: sha(out / name) for name in ("build.sh", "pv_wave.hip")},
        }
        (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--pull",
                "never",
                "-v",
                str(out) + ":/work",
                "-w",
                "/work",
                "--entrypoint",
                "bash",
                image,
                "build.sh",
                "pv_wave.hip",
                *a.args,
            ],
            check=True,
        )
        report["binary"] = sha(out / "pv_wave.so")
        (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    # Reuse the handoff preamble verbatim for device, shared lock, idle check,
    # paired render/card, compiler and mounts. Do not touch the handoff script.
    base = script[: script.index('case "$action" in\n    pair)')]
    base = base.replace("timeout --kill-after=20s 25m", "timeout --kill-after=20s 160m")
    extra = []
    if a.inputs:
        extra += ["-v", str(a.inputs.resolve(strict=True)) + ":/cases:ro"]
    if a.action in ("capture", "capturepv"):
        assert a.capture_to
        a.capture_to.mkdir(mode=0o700)
        extra += ["-v", str(a.capture_to.resolve()) + ":/captured"]
    base = base.replace("--shm-size=8g", shlex.join(extra) + " --shm-size=8g")
    base += '\ncp "$repo"/research/bw1000_pv/*.{hip,py,sh} "$out"/\n'
    base += (
        "printf '%s\\n' "
        + shlex.quote(
            json.dumps(
                {
                    "args": sys.argv[1:],
                    "source": {
                        p.name: sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".hip", ".sh")
                    },
                }
            )
        )
        + ' > "$out/run.json"\n'
    )
    commands = {
        "breakdown": ["breakdown", "custom", "/work/operator_base.py"],
        "sharing": ["sharing", "custom", "/work/sharing.py"],
        "split": ["split", "custom", "/work/split_error.py"],
        "survey": ["survey", "custom", "/work/survey.py"],
        "micro": ["micro", "custom", "/work/micro.py"],
        "expgrid": ["expgrid", "custom", "/work/exp_grid.py"],
        "bounds": ["bounds", "custom", "/work/bounds.py"],
        "stress": ["stress", "custom", "/work/stress.py"],
        "windows": ["windows", "custom", "/work/windows.py"],
        "ablate": ["ablate", "custom", "/work/ablate.py"],
        "copy": ["copy", "custom", "/work/copy_check.py"],
        "pmc": ["pmc", "custom", "/work/pmc.py"],
        "clocks": ["clocks", "custom", "/work/clocks.py"],
        "op": ["op", "custom", "/work/pv_op.py"],
        "capture": ["capture", "custom", "/work/pv_capture.py"],
        "capturepv": ["capturepv", "custom", "/work/pv_capture.py"],
        "model": ["model", "custom", "/work/pv_model.py"],
        "stage": ["stage", "custom", "/work/pv_model.py", "--natural"],
        "frozen": ["frozen", "custom", "/work/pv_frozen.py"],
        "bf16": ["bf16", "official", "/work/pv_official.py", "--arm", "bf16"],
        "native": ["native", "official", "/work/pv_official.py", "--arm", "native"],
    }
    if a.action == "micro":
        source = "micro.hip"
        base += (
            'docker run --rm --pull=never --network none --name "flagos-$label-build" '
            '-v "$out:/work" -w /work --entrypoint bash "$image" build.sh '
            + shlex.join([source, *a.args])
            + "\n"
        )
    elif a.action in (
        "op",
        "clocks",
        "pmc",
        "copy",
        "ablate",
        "stress",
        "windows",
        "model",
        "stage",
        "capturepv",
    ):
        tested = (
            a.compiled
            if a.action in ("op", "clocks", "pmc", "copy", "ablate", "stress", "windows")
            else a.verified
        )
        if tested is None:
            raise ValueError("Need --compiled for op or --verified for model and stage")
        run = json.loads((tested / "run.json").read_text())
        assert run["source"]["pv_wave.hip"] == sha(HERE / "pv_wave.hip")
        lib = tested.resolve() / "pv_wave.so"
        if a.action in ("op", "clocks", "pmc", "copy", "ablate", "stress", "windows"):
            assert sha(lib) == run["binary"]
        else:
            proof = json.loads((tested / "op.json").read_text())
            assert proof["binary"] == sha(lib) and proof["verified"]
            assert proof["stage"] == sha(HERE / "pv_stage.py")
            assert run["source"]["risk.py"] == sha(HERE / "risk.py")
            base += "cp " + shlex.quote(str(tested.resolve() / "op.json")) + ' "$out/proof.json"\n'
        base += "cp " + shlex.quote(str(lib)) + ' "$out/pv_wave.so"\n'
    if a.action in commands:
        base += (
            "docker_case " + shlex.join(commands[a.action] + ([] if a.action == "micro" else a.args)) + "\n"
        )
    run = subprocess.run(["bash", "-c", base, str(REPLAY), "operators", str(out), str(a.gpu)])
    if run.returncode:
        raise SystemExit(run.returncode)


if __name__ == "__main__":
    launch()
