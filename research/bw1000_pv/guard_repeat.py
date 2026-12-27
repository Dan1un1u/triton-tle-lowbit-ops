"""Rerun the layer-43 guard on an already measured, clean 'guarded' build.

This is for the original development panel only. Keep the earlier next_run
and runner entry points so the kernel binaries and proof paths cannot drift.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from flow_repeat import field
from next_run import POLICIES, check_cases
from prefill_rules import plan, validated


def derive(command, root):
    """Only redirect output and guard two previously unprotected sites."""
    result = list(command)
    dest = Path(field(result, "--out"))
    root = Path(root).resolve()
    if dest.name not in ("fixed", "candidate") or root != dest.parent:
        raise ValueError("Use the original panel build")
    if "--panel" in result or "--prefill-map" not in result:
        raise ValueError("Only a development panel with a declared policy is eligible")
    for key, name in (("--verified","op"), ("--page-proof","mvshadow"),
                      ("--mv-proof","mvshadow"), ("--moe-proof","moe"), ("--route-proof","route")):
        if field(result, key) != str(root / name):
            raise ValueError("Unexpected proof path")
    start = result.index("--prefill-map") + 1
    stop = next((i for i in range(start, len(result)) if result[i].startswith("--")), len(result))
    old = tuple(result[start:stop])
    new = POLICIES["guard43"]
    src = validated(plan(old)[0])
    dst = validated(plan(new)[0])
    delta = {k:(src[k],dst[k]) for k in src if src[k] != dst[k]}
    if old != POLICIES["guarded"] or delta != {(24576,43):(1246,1215), (32768,43):(1246,1215)}:
        raise ValueError("The only permitted change is P255 on layer 43 of the two long chunks")
    result[start:stop] = new
    result[result.index("--out")+1] = str(root / ("guard-" + dest.name))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", type=Path, default=Path(__file__).with_name("next_run.py"))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--steps", nargs="+", choices=("fixed","candidate"), default=["fixed","candidate"])
    parser.add_argument("options", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    if not __debug__ or a.options[:1] != ["--"] or len(set(a.steps)) != len(a.steps):
        raise ValueError("Supply options to next_run after --. Use assertions and unique steps")
    options = a.options[1:]
    if {"--steps", "--plan", "--panel", "--holdout-subdir"}.intersection(options):
        raise ValueError("Invalid extra argument")
    root = Path(field(options, "--root")).resolve()
    entry = a.entry.resolve(strict=True)
    assert entry.name == "next_run.py"
    plan_cmd = [sys.executable, "-B", str(entry), *options, "--steps", *a.steps, "--plan"]
    raw = subprocess.run(plan_cmd, check=True, text=True, capture_output=True).stdout.splitlines()
    calls = [derive(shlex.split(s), root) for s in raw if s]
    assert len(calls) == len(a.steps)
    for step, cmd in zip(a.steps, calls):
        assert Path(cmd[2]) == entry.with_name("runner.py")
        output = Path(field(cmd,"--out"))
        assert output.name == "guard-" + step
        if not a.plan and (output.exists() or output.is_symlink() or output.resolve() != output):
            raise FileExistsError(output)
        print(shlex.join(cmd), flush=True)
    if a.plan:
        return
    if "candidate" in a.steps:
        check_cases(Path(field(options, "--cases")), False, True)
    os.umask(0o077)
    env = dict(os.environ)
    for key in ("BW1000_ATTENTION_BUILD", "BW1000_ATTENTION_FROM", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    for cmd in calls:
        subprocess.run(cmd, check=True, cwd=entry.parent, env=env)


if __name__ == "__main__":
    main()
