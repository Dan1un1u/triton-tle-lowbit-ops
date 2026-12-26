"""Run the published BW1000 recipe from a separate, pinned checkout.

The driver and post-processing tools may be newer than the measured source.
They cannot supply the kernels or the integration scripts for a timed run.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from runner import HERE, ROOT, sha
from workflow import STEPS

DEFAULT = "b80h"
RELEASES = tuple(
    k for k in ("b74g", "b79h", "b80h", "b82h") if (HERE / "evidence" / (k + "-release.json")).is_file()
)


def recipe(name):
    if name not in RELEASES:
        raise ValueError("Unknown pinned release")
    return json.loads((HERE / "evidence" / (name + "-release.json")).read_bytes())


AUX = {"confirmation-capture", "confirmation"}
STAGES = STEPS + ("reserve", "challenge", "front", "front-causal", *sorted(AUX))
REL = Path("research/bw1000_pv")


def pinned(source, record):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if source == ROOT or git("rev-parse", "HEAD") != record["source"]:
        raise ValueError("Select the separate checkout at " + record["source"])
    paths = ["backends/hygon_bw1000", "portable", str(REL)]
    if git("status", "--porcelain", "--untracked-files=normal", "--", *paths):
        raise ValueError(
            "Pinned BW1000 inputs were changed. Use a clean, separate worktree for reproduction."
        )
    if not (source / REL / "workflow.py").is_file():
        raise ValueError("Give the repository root of the pinned worktree")


def confirm_build(out, record):
    b = out / "build"
    manifest = json.loads((b / "run.json").read_bytes())
    if [x for x in manifest["args"] if x.startswith("-D")] != ["-DPV_FAMILY=" + str(record["family"])]:
        raise ValueError("Wrong compile family")
    if sha(b / "pv_wave.so") != record["binary"] or manifest["binary"] != record["binary"]:
        raise ValueError("Compiled library differs from the published build. Inspect flags and compiler.")


def commands(args):
    record = recipe(getattr(args, "release", DEFAULT))
    root = args.out.resolve()
    source = args.source.resolve(strict=True)
    captures = (args.captures or root / "captures").resolve()
    for path in (root, captures):
        if any(path.is_relative_to(d) for d in (source, ROOT)):
            raise ValueError("Keep results and captures outside both Git worktrees")
    if len(args.steps) != len(set(args.steps)):
        raise ValueError("A phase should run only once")
    for phase in args.steps:
        script = HERE if phase in AUX else source / REL
        call = [
            sys.executable,
            "-B",
            str(script / "workflow.py"),
            phase,
            "--variant",
            str(record["variant"]),
            "--family",
            str(record["family"]),
            "--out",
            str(root),
            "--gpu",
            args.gpu,
            "--captures",
            str(captures),
        ]
        if args.cases:
            call += ["--cases", str(args.cases.resolve())]
        if phase == "confirmation":
            call += ["--op-source", str(source)]
        if args.plan:
            call.append("--plan")
        yield phase, call


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--release",
        choices=RELEASES,
        default=DEFAULT,
        help="Which measured family, binary and integration to reproduce",
    )
    p.add_argument("steps", nargs="+", choices=STAGES)
    p.add_argument(
        "--source", type=Path, required=True, help="Pinned Git worktree, separate from this driver"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", required=True, help="One idle render node, constant in this comparison")
    p.add_argument("--captures", type=Path)
    p.add_argument("--cases", type=Path)
    p.add_argument("--plan", action="store_true", help="Check pinned checkout and print commands only")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    os.umask(0o077)
    source = a.source.resolve(strict=True)
    record = recipe(a.release)
    pinned(source, record)
    env = dict(os.environ)
    for key in ("BW1000_ATTENTION_BUILD", "BW1000_ATTENTION_FROM", "PYTHONOPTIMIZE", "PYTHONPATH"):
        env.pop(key, None)
    have_build = False
    needs_build = {
        "tail",
        "stress",
        "causal",
        "front-causal",
        "equivalence",
        "counters",
        "challenge",
        "replay",
        "numeric",
        "live",
        "fixed",
        "recapture",
        "natural",
        "confirmation",
    }
    for phase, call in commands(a):
        if phase in needs_build and not a.plan and not have_build:
            confirm_build(a.out, record)
            have_build = True
        print(shlex.join(call), flush=True)
        subprocess.run(call, env=env, check=True)
        if phase == "build" and not a.plan:
            confirm_build(a.out, record)
            have_build = True


if __name__ == "__main__":
    main()
