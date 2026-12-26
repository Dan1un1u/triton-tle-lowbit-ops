"""Run CPU-only release review or summarize private pairs with the local image.

Example: python3 -B research/bw1000_pv/offline.py review --subset original
Only the selected project history is copied. Never mount the live Git database,
user directory, host environment, device nodes, weights or credentials.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REL = Path("research/bw1000_pv")
ROOT = Path(__file__).resolve().parents[2]


def snapshot(tmp):
    def git(base, *args):
        return subprocess.check_output(["git", "-C", str(base), *args], text=True).strip()

    rev = git(ROOT, "rev-parse", "HEAD")
    print("Checking committed research at", rev, file=sys.stderr, flush=True)
    git(tmp, "init", "--quiet", "--initial-branch=empty")
    # Fetch one local, already reachable commit and its ancestors into a
    # brand-new repository without inheriting the original remote configuration.
    git(
        tmp,
        "fetch",
        "--no-write-fetch-head",
        "--quiet",
        "--no-tags",
        "--no-recurse-submodules",
        str(ROOT),
        "HEAD:refs/heads/measured",
    )
    assert git(tmp, "rev-parse", "refs/heads/measured") == rev
    assert not git(tmp, "remote")
    git(tmp, "checkout", "--quiet", "measured", "--", str(REL))
    assert not (tmp / ".git/objects/info/alternates").exists()
    return json.loads((tmp / REL / "evidence/b80h-receipt.json").read_bytes())["image"]


def command(tmp, image, subset, pairs):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("Expected a content-addressed image")
    if not tmp.is_absolute() or ":" in str(tmp):
        raise ValueError("Use a Linux scratch directory with no colon")
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=128m",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "MKL_NUM_THREADS=1",
        "-v",
        f"{tmp}:/archive:ro",
        "-w",
        "/archive/research/bw1000_pv",
        "--entrypoint",
        "python3",
    ]
    if pairs:
        cmd += [
            "-i",
            image,
            "-B",
            "-c",
            "import json,sys,stage; print(json.dumps(stage.analyze(json.load(sys.stdin)),allow_nan=False,indent=2))",
        ]
    else:
        cmd += [image, "-B", "review.py", *(["--subset", *subset] if subset else [])]
    return cmd


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("review").add_argument("--subset", nargs="+", default=[])
    p = modes.add_parser("summarize")
    p.add_argument("pairs", type=Path, help="Input sanitized pairs.json from workflow pack")
    p.add_argument("out", type=Path, help="New summary file outside Git")
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="bwpv-review-") as root:
        tmp = Path(root).resolve(strict=True)
        image = snapshot(tmp)
        if args.action == "review":
            subprocess.run(command(tmp, image, args.subset, False), check=True)
            return
        data = args.pairs.read_bytes()
        parsed = json.loads(data)
        if (
            not isinstance(parsed, dict)
            or len(parsed.get("rows", [])) != 384
            or len(parsed.get("receipts", [])) != 4
        ):
            raise ValueError("Expected 384 sanitized request rows and four receipts")
        if args.out.resolve().is_relative_to(ROOT):
            raise ValueError("Keep run output outside the study")
        result = subprocess.check_output(command(tmp, image, [], True), input=data)
        report = json.loads(result)
        if set(report["speed"]) != {"bf16", "native", "frozen", "pv"}:
            raise ValueError("Expected all four arms")
        with args.out.open("xb") as f:
            f.write(result)


if __name__ == "__main__":
    main()
