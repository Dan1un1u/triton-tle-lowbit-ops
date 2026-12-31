"""Restore and invoke a frozen per-chip Qwen3 replay from a single project checkout."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "baselines/qwen3_30b_w8a8.json"


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *map(str, args)], cwd=cwd, text=True).strip()


def restore(commit, dest):
    if dest.exists():
        if not (dest / ".git").is_dir() or git("rev-parse", "HEAD", cwd=dest) != commit:
            raise ValueError(f"{dest} already exists with a different checkout")
        if git("status", "--porcelain", "--untracked-files=normal", cwd=dest):
            raise ValueError(f"Existing replay checkout has local changes. Select a fresh --dest: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # This checkout is independent of the developer's index and branch.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        git("init", "-q", stage)
        present = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        source = ROOT.as_uri() if present else git("remote", "get-url", "origin")
        git("fetch", "-q", "--no-tags", "--depth=1", source, commit, cwd=stage)
        git("config", "core.autocrlf", "false", cwd=stage)
        git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=stage)
        if git("rev-parse", "HEAD", cwd=stage) != commit:
            raise ValueError("Fetched checkout differs from baseline")
        stage.rename(dest)


def prepare_candidate(chip, dest):
    source = ROOT / "src/lowbit_ops"
    shutil.copytree(source, dest / "lowbit_ops", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "c8_pipeline", "c8-decode-host-compat-v2", "cols3x4", "s296", "r44"))
    if chip == "hygon_bw1000":
        worker = dest / "backends/hygon_bw1000/baselines/qwen3-30b-20261209/runtime/bw1000_decode_load_worker.py"
        target = "lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_decode_load_worker"
    else:
        old_backend = dest / "backends/mthreads_s5000"
        worker = old_backend / "portable_runtime.py"
        target = "lowbit_ops.integrations.vllm.mthreads_s5000.portable_runtime"
        native = dest / "lowbit_ops/backends/mthreads_s5000"
        for lib in [*old_backend.glob("*.so"), dest / "qwen3_int8/s5000-prefill-vector.so"]:
            shutil.copyfile(lib, native / lib.name)
    worker.write_text(
        "from importlib import import_module\nimport sys\n"
        f"module = import_module({target!r})\n"
        "print('LOWBIT_CANDIDATE_WORKER', module.__file__, flush=True)\n"
        "sys.modules[__name__] = module\n", encoding="utf-8")
    info = {"frozen_commit": git("rev-parse", "HEAD", cwd=dest), "source_commit": git("rev-parse", "HEAD"),
            "source_changes": git("status", "--short", "--", "src/lowbit_ops"), "worker": target}
    (dest / "candidate.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def prepare_c8_candidate(frozen_commit, dest):
    backend = ROOT / "src/lowbit_ops/backends/ascend_910c"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        for folder in ("c8_pipeline", "c8-decode-host-compat-v2"):
            shutil.copytree(backend / folder, stage / folder,
                            ignore=shutil.ignore_patterns("*.o", "__pycache__", "*.pyc"))
        info = {
            "frozen_commit": frozen_commit,
            "source_commit": git("rev-parse", "HEAD"),
            "source_changes": git("status", "--short", "--", backend.relative_to(ROOT)),
        }
        (stage / "candidate.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        stage.rename(dest)
    pipeline = dest / "c8_pipeline"
    return pipeline / "replay.sh", pipeline / "README.md"


def verify_candidate_load(chip, checkout, arguments):
    # Both frozen launchers resolve relative paths from their checkout.
    if chip == "mthreads_s5000":
        lock_path = checkout / "backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json"
        default_root = json.loads(lock_path.read_text())["server"]["root"]
        project = Path(os.environ.get("FLAGOS_S5000_ROOT", default_root))
        log = checkout / project / "reports" / (arguments[1] + "-w8a8") / "worker.log"
    else:
        log = checkout / arguments[1] / "w8a8.log"
    info = json.loads((checkout / "candidate.json").read_text())
    module_suffix = "/" + info["worker"].replace(".", "/") + ".py"
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "LOWBIT_CANDIDATE_WORKER " in line and line.strip().endswith(module_suffix):
                print(f"Verified candidate {info['worker']} in {log}", flush=True)
                return
    raise RuntimeError(f"Expected candidate worker {info['worker']} did not report its source in {log}")


def main(argv=None):
    index = json.loads(INDEX.read_text(encoding="utf-8"))["platforms"]
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Append -- followed by the chip launcher's arguments to run it on the target server.")
    parser.add_argument("chip", choices=sorted(index))
    parser.add_argument("--dest", type=Path, help="personal directory for the frozen source checkout")
    parser.add_argument("--candidate", action="store_true",
                        help="prepare this checkout's 910C, BW1000 or S5000 candidate in a new --dest")
    args_list = list(sys.argv[1:] if argv is None else argv)
    separator = args_list.index("--") if "--" in args_list else len(args_list)
    args = parser.parse_args(args_list[:separator])
    entry = index[args.chip]
    if args.chip == "kunlun_p800":
        receipt = ROOT.parent / "receipt.json"
        if receipt.is_file() and json.loads(receipt.read_bytes()).get("mode") == "candidate":
            parser.error("This command restores the frozen P800 tree. Use python3 ../run.py prepare RUN_DIR.")
    if args.chip != "kunlun_p800":
        print("Historical replay / 历史复跑入口。当前整模研究版本请查 "
              f"python benchmarks/pipeline.py show {args.chip} attention "
              "(MoE 使用 moe)。", file=sys.stderr)
    if not entry.get("handoff"):
        parser.error(f"{args.chip}: {entry['status']}")
    c8_candidate = args.candidate and args.chip == "ascend_910c"
    arguments = args_list[separator + 1:]
    if args.candidate:
        if args.chip not in ("ascend_910c", "mthreads_s5000", "hygon_bw1000") or not args.dest or args.dest.exists():
            parser.error("--candidate requires 910C, BW1000 or S5000 and a new --dest")
        if separator < len(args_list):
            if c8_candidate and arguments != ["e2e"]:
                parser.error("910C candidate end-to-end replay expects -- e2e")
            if not c8_candidate and arguments[:1] != ["pair"]:
                parser.error("candidate end-to-end replay expects -- pair followed by the chip launcher's arguments")
    dest = (args.dest or ROOT / ".artifacts" / "handoffs" / (args.chip + "-" + entry["handoff"][:8])).resolve()
    if c8_candidate:
        script, handbook = prepare_c8_candidate(entry["handoff"], dest)
    else:
        restore(entry["handoff"], dest)
        if args.candidate:
            prepare_candidate(args.chip, dest)
        script = dest / entry["replay"]
        handbook = dest / entry["handbook"]
    if not script.is_file() or not handbook.is_file():
        raise FileNotFoundError("Pinned handbook or replay launcher is missing")
    kind = "Candidate directory" if args.candidate else "Checkout"
    print(f"{args.chip} {entry['handoff']}\n{kind}: {dest}\nHandbook: {handbook}\nLauncher: {script}", flush=True)
    if separator < len(args_list):
        interpreter = sys.executable if script.suffix == ".py" else "bash"
        if c8_candidate:
            arguments.append("--candidate")
        subprocess.run([interpreter, str(script), *arguments], cwd=dest, check=True)
        if args.candidate and not c8_candidate:
            verify_candidate_load(args.chip, dest, arguments)


if __name__ == "__main__":
    main()
