"""Run the repository's pipeline checks locally on the checked-out candidate."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="upstream/main or the exact PR base SHA")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    for command in (
        ["benchmarks/pipeline.py", "check", "--git"],
        ["benchmarks/pipeline.py", "pr", "--base", args.base, "--head", "HEAD"],
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_pipeline*.py"],
    ):
        subprocess.run([sys.executable, "-B", *command], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
