"""Assemble the P800 worker in a personal directory with the measured import layout."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = ROOT / "src/lowbit_ops/backends/kunlun_p800"
WORKER = ROOT / "src/lowbit_ops/integrations/vllm/kunlun_p800"
BASELINE = ROOT / "baselines/kunlun_p800/qwen3-30b-20261211"
REPLAY_SCHEMA = 4


def copy_files(source, destination, patterns):
    destination.mkdir(parents=True, exist_ok=True)
    for pattern in patterns:
        for path in sorted(source.glob(pattern)):
            shutil.copyfile(path, destination / path.name)


def stage(dest):
    dest.mkdir(parents=True)
    shared = dest / "shared"
    backend = shared / "backends/kunlun_p800"
    copy_files(BACKEND, backend, ("*.py", "*.xpu"))
    shutil.copytree(BACKEND / "replay_abi", shared, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    copy_files(BACKEND / "prefill", dest, ("*.py",))
    copy_files(BACKEND / "native", dest, ("*.xpu", "*.hpp"))
    copy_files(WORKER, dest, ("*.py",))
    copy_files(HERE / "harness", dest, ("*.py",))
    copy_files(HERE / "harness/official", dest / "official", ("*.py",))
    copy_files(HERE / "evaluation", dest / "evaluation", ("*.py", "*.sha256"))
    copy_files(BASELINE / "workload", dest, ("*.json", "*.dat"))
    # Never stage the historical long or short Attention kernel as the current one.
    shutil.copytree(BASELINE / "native", dest, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("p800_history_640_depth3.xpubin",
                                                  "p800_critical_early_kv.xpubin"))
    for dirname in ("results", "traces", "cache"):
        (dest / dirname).mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    record = {
        "replay_schema": REPLAY_SCHEMA,
        "commit": git("rev-parse", "HEAD"),
        "source_changes": git("status", "--porcelain", "--", str(BACKEND), str(WORKER),
                              str(HERE), str(BASELINE)).splitlines(),
        "worker": "p800_chunk_profile_worker.PackedDecodeWorker",
    }
    (dest / "replay-source.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(dest)


def check_stage(dest):
    record = json.loads((dest / "replay-source.json").read_text(encoding="utf-8"))
    if record.get("replay_schema") != REPLAY_SCHEMA:
        raise ValueError(f"{dest} uses an incompatible replay layout. Run replay.sh prepare with a new directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate a prepared run directory")
    parser.add_argument("directory", type=Path, help="personal run directory")
    args = parser.parse_args()
    try:
        action = check_stage if args.check else stage
        action(args.directory.resolve())
    except (OSError, ValueError) as error:
        parser.error(str(error))
