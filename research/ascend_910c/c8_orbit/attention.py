"""Build and replay the production Ascend C8 Attention S8 kernel on the 910C host."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backends/ascend_910c/replay"
SOURCE = BACKEND / "c8_attention"
PIPELINE = BACKEND / "c8-prefill-swiglu-pipeline-v1"
PROJECT = Path("/data/flagos-qwen3-int8-2507")
FROZEN = PROJECT / "reports/quant-attention-resume-migration-bpGYpi"
SHARED = "c8-shared-main-k-build-v2"
TAIL = "c8-tail-score-replay-v1"
MODEL = "c8-decode-host-compat-v2"
IMAGE = "local/flagos-qwen3-int8:ascend-flagtree-2507"
IMAGE_ID = "sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a"
BASELINE = "828a642e8f52487415fe196eacc39ed24cd6bb79b826332adadab46d13f27bef"
F16 = "efb43bf981c9331a3416bc588b3d02e092245e9adf778327cb57303fa87afa51"

# Only kernels with the grouped logical task mapping accept the compact grid.
GROUPED_S8 = {
    "dde27c5f0d5adff82ba5d1314d7e4868eca3c392b5ed0ced850953a6f8ab437d",  # KV448
    "2c5c48c6ca093524c58860cb6e457648a582bce94c9038886f19ab253db081aa",  # PVRW448
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    Path(stream.name).replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace_once(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError(f"Unexpected template {path}: {old}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def stage_s8_grid(stage, sha, mode):
    """Patch only the run-local SharedLink used by this exact S8 binary."""
    if sha not in GROUPED_S8:
        raise ValueError("Unverified grouped S8 object, refusing to launch")
    if mode not in ("candidate", "s8", "zw"):
        raise ValueError("Unexpected S8 mode")
    # Operator replay also loads the frozen s8 in the same process. The model
    # uses s8 for its candidate and a separate f16 link for the 16K context.
    entry = "        class SharedLink:\n            def __getitem__(self, grid):\n"
    launch = "                kernel = link[grid]"
    guard = f"""                if mode == {mode!r}:
                    if state.binary_ids[mode] != {sha!r}:
                        raise ValueError("Grouped S8 binary mismatch")
                    if QUERY != 8192 or context not in (24576, 32768) or tuple(grid) != (128, 8, 1):
                        raise ValueError("Unexpected grouped S8 launch")
                    grid = (64, 7, 1)
"""
    path = stage / "c8_shared_prefill.py"
    replace_once(path, entry + launch, entry + guard + launch)
    if mode == "zw":
        # Count actual submissions, just as PagedInt8PVLink does on the INT8 arms.
        target = "                    kernel(q, packed[0], v, scale, words, *args, **kwargs)"
        replace_once(path, target, target + """
                    if mode == 'zw':
                        state.zw_launches = getattr(state, 'zw_launches', 0) + 1""")
    print("S8 replay configured for 448 blocks", mode, sha, flush=True)


def source_ids(source):
    files = [source / "build.sh", *sorted((source / "kernels").glob("*.cce")),
             source / "kernels/shared-s8.mlir"]
    return {str(p.relative_to(source)): digest(p) for p in files if p.is_file()}


def build(work):
    if SOURCE in work.parents:
        raise ValueError("Choose a build directory outside the kernel source")
    work.mkdir(parents=True)
    source = work / "source"
    shutil.copytree(SOURCE, source, ignore=shutil.ignore_patterns("*.o", "*.bc", "__pycache__"))
    objects = work / "objects"
    objects.mkdir()
    print("Compiler log", work / "build.log", flush=True)
    command = [
        "docker", "run", "--rm", "--network", "none", "--pull=never",
        "-v", f"{source}:/source:ro", "-v", f"{objects}:/result",
        "--entrypoint", "/bin/bash", IMAGE_ID, "/source/build.sh",
    ]
    with (work / "build.log").open("w") as log:
        build_process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    (objects / "driver.status").write_text(f"{build_process.returncode}\n")
    sha = digest(objects / "shared-s8.o")
    save(work / "build.json", dict(image=IMAGE_ID, source=source_ids(source),
                                  sha256=sha, same_as_frozen=sha == BASELINE))
    print("shared-s8.o", sha, "identical to frozen" if sha == BASELINE else "changed")


def check_build(work):
    manifest = read(work / "build.json")
    if manifest["source"] != source_ids(SOURCE) or manifest["source"] != source_ids(work / "source"):
        raise ValueError("Source changed since build. Build again with a new --work.")
    sha = digest(work / "objects/shared-s8.o")
    if sha != manifest["sha256"] or manifest["image"] != IMAGE_ID:
        raise ValueError("Candidate differs from build manifest")
    return sha


def new_run(exclude):
    # Never write through an archive symlink. Only excluded directories are writable.
    run = Path(tempfile.mkdtemp(prefix="quant-attention-resume-attn-", dir=PROJECT / "reports"))
    print("Run directory", run, flush=True)
    for item in FROZEN.iterdir():
        if item.is_dir() and item.name not in exclude:
            (run / item.name).symlink_to(item, target_is_directory=True)
    return run


def operator(work, board, sha, vector_counters):
    run = new_run({TAIL})
    stage = run / TAIL / "input"
    shutil.copytree(FROZEN / TAIL / "input", stage)
    launcher = stage / "run-replay.sh"
    if digest(launcher) != "529ce5887766583300835fb9cf542e2e6d2ed8207da9fa19f2cc7f49a11cab5e":
        raise ValueError("Unexpected tail replay launcher")
    stage_s8_grid(stage, sha, "candidate")
    shutil.copyfile(Path(__file__).with_name("attention_worker.py"), stage / "attention_worker.py")
    shutil.copyfile(work / "objects/shared-s8.o", stage / "shared-s8.o")
    replace_once(launcher, "$1==1 && $2==0 && $3==2", f"$1=={board} && $2==0 && $3=={2 * board}")
    replace_once(launcher, "proc-mem -i 1 ", f"proc-mem -i {board} ")
    replace_once(launcher, "for device in 0 1; do", "for device in 0; do")
    replace_once(launcher, "ASCEND_VISIBLE_DEVICES=2 ", f"ASCEND_VISIBLE_DEVICES={2 * board} ")
    extra = " --vector-counters" if vector_counters else ""
    replace_once(launcher, "timeout --kill-after=15s 240s docker", "timeout --kill-after=15s 480s docker")
    replace_once(launcher, "/variant/c8_tail_score_experiment.py bench /result/report.json",
                 f"/variant/attention_worker.py /result/report.json {board} {sha}{extra}")
    subprocess.run(["bash", launcher, run], check=True)
    result = stage.parent / "report.json"
    report = read(result)
    check_operator(report, sha)
    for rank, contexts in report["ranks"].items():
        for context, row in contexts.items():
            print(f"rank {rank} KV {context} (ms)", row["timings_ms"], flush=True)
    print("Attention A/B", result, flush=True)
    save(work / "operator.json", {"report": str(result), "sha256": digest(result),
                                  "board": board, "kernel": sha, "same_as_frozen": sha == BASELINE})


def check_operator(report, sha):
    if not report["completed"] or report["binary_sha256"] != {"s8": BASELINE, "candidate": sha}:
        raise ValueError("Incomplete or mismatched Attention replay")
    if report["query_tokens"] != 8192 or report["rounds"] != 24:
        raise ValueError("Unexpected tail shape or sample count")
    for rank in ("0", "1"):
        for context in ("24576", "32768"):
            row = report["ranks"][rank][context]
            for case in ("normal", "forced_fallback"):
                proof = row["checks"][case]["candidate"]
                if not (proof["finite"] and 0 <= proof["complete"] < .01 and proof["flags_equal"]
                        and proof["rejected"] == proof["reference_rejected"]
                        and (case == "normal" or proof["rejected"] > 0)):
                    raise ValueError((rank, context, case, proof))
            for edge in ("ready", "complete"):
                proof = row["graph_checks"][edge + "_candidate"]
                if not (proof["finite"] and 0 <= proof["complete"] < .01):
                    raise ValueError((rank, context, edge, proof))


def check_model(report, board, sha):
    if not report["completed"] or len(report["samples"]) != 12 or len(report["warmups"]) != 2:
        raise ValueError("Incomplete C8 model run")
    if report["physical_board"] != board or report["physical_devices"] != [board * 2, board * 2 + 1]:
        raise ValueError("Unexpected 910C board")
    expected = {"16384": F16, "24576": sha, "32768": sha}
    for pair in report["warmups"] + report["samples"]:
        for arm in ("pipe8", "serial"):
            workers = pair[arm]["attention_dispatch"]
            if sorted(worker["rank"] for worker in workers) != [0, 1]:
                raise ValueError("Missing Attention rank")
            for worker in workers:
                if (worker["context_binaries"] != expected or
                        worker["context_calls"] != dict.fromkeys(expected, 48)):
                    raise ValueError(f"Unexpected Attention dispatch: {worker}")
    checks = report["shared_reference"]
    contexts = [16384] * 3 + [24576] * 3 + [32768] * 3
    if len(checks) != 2 or any(sorted(c["context"] for c in group) != contexts for group in checks):
        raise ValueError("Missing live Attention reference checks")
    errors = [case["same_precision_l2"] for group in checks for case in group]
    if not all(0 <= error < .01 for error in errors):
        raise ValueError(f"Attention L2 failed: {errors}")
    return max(errors)


def pipe8_times(summary):
    timings = {row["phase"]: row["pipe8_p50_ms"] for row in summary["phases"]}
    if set(timings) != {"Prefill", "Decode", "整请求"} or not all(ms > 0 for ms in timings.values()):
        raise ValueError("Invalid C8 phase summary")
    return timings


def model_run(work, board, sha, arm):
    # Keep the same frozen SwiGLU pipeline in both runs.
    run = new_run({MODEL, SHARED, "prefill-fixpipe", "swiglu-prefill-tile32"})
    shared = run / SHARED
    shared.mkdir()
    frozen = FROZEN / SHARED
    binary = frozen / "shared-s8.o" if arm == "baseline" else work / "objects/shared-s8.o"
    shutil.copyfile(binary, shared / "shared-s8.o")
    shutil.copyfile(frozen / "shared-f16.o", shared / "shared-f16.o")
    if digest(shared / "shared-s8.o") != sha or digest(shared / "shared-f16.o") != F16:
        raise ValueError("Staged Attention binary mismatch")
    (shared / "result-sha256.txt").write_text(f"{sha}  shared-s8.o\n{F16}  shared-f16.o\n")
    shutil.copyfile(binary.parent / "driver.status", shared / "driver.status")
    for name in ("prefill-fixpipe", "swiglu-prefill-tile32"):
        (run / name).mkdir()
    for obj in (PIPELINE / "kernels").glob("*.o"):
        folder = "swiglu-prefill-tile32" if obj.name == "tile32-tree.o" else "prefill-fixpipe"
        shutil.copyfile(obj, run / folder / obj.name)
    output = run / MODEL / "w8a8"
    output.mkdir(parents=True)
    (run / MODEL / "trajectory").symlink_to(FROZEN / MODEL / "trajectory", target_is_directory=True)
    stage = run / MODEL / "w8a8-input"
    subprocess.run([sys.executable, PIPELINE / "prepare_overlay.py", stage], check=True)
    if arm == "candidate":
        stage_s8_grid(stage, sha, "s8")
    launcher = stage / "run.sh"
    bench = stage / "bench_c8_vllm_32k.py"
    devices = [board * 2, board * 2 + 1]
    replace_once(launcher, "proc-mem -i 3 ", f"proc-mem -i {board} ")
    replace_once(launcher, "ASCEND_VISIBLE_DEVICES=6,7 ", f"ASCEND_VISIBLE_DEVICES={devices[0]},{devices[1]} ")
    replace_once(bench, "physical_devices=[6, 7], physical_board=3,",
                 f"physical_devices={devices}, physical_board={board},")
    # Retain the worker metadata already collected by the benchmark, outside the timer.
    replace_once(bench, 'return metrics(row) | {"fixed_decode_workers": replaced,',
                 'dispatch = [{key: state[key] for key in ("rank", "context_calls", "context_binaries")}\n'
                 '                    for state in row["attention_workers"]]\n'
                 '        return metrics(row) | {"attention_dispatch": dispatch, "fixed_decode_workers": replaced,')
    subprocess.run(["bash", launcher, run], check=True)
    raw = output / "paired/c8-result.json"
    subprocess.run([sys.executable, PIPELINE / "summarize.py", raw], check=True, stdout=subprocess.DEVNULL)
    report = read(raw)
    peak = check_model(report, board, sha)
    summary = read(raw.with_name("summary.json"))
    result = dict(report=str(raw), sha256=sha, peak_attention_l2=peak, pipe8_ms=pipe8_times(summary))
    print(arm, result, flush=True)
    return result


def e2e(work, board, sha):
    proof = read(work / "operator.json")
    path = Path(proof["report"])
    if digest(path) != proof["sha256"]:
        raise ValueError("Operator result changed")
    check_operator(read(path), sha)
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"], cwd=PIPELINE, check=True)
    control = model_run(work, board, BASELINE, "baseline")
    candidate = model_run(work, board, sha, "candidate")
    speedup = {key: value / candidate["pipe8_ms"][key] for key, value in control["pipe8_ms"].items()}
    save(work / "e2e.json", dict(board=board, baseline=control, candidate=candidate,
                                speedup=speedup, operator_report=str(path)))
    print("Attention A/B speedup", speedup, flush=True)


def check_board(mapping, board):
    devices = {}
    for line in mapping.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[0] == str(board) and fields[1] in ("0", "1"):
            devices[int(fields[1])] = int(fields[2])
    if devices != {0: 2 * board, 1: 2 * board + 1}:
        raise ValueError(f"Unexpected logical dies for physical board {board}: {devices}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "operator", "e2e"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--board", type=int, choices=range(8))
    parser.add_argument("--vector-counters", action="store_true",
                        help="add direct-launch Vector PMU probes to the graph operator benchmark")
    args = parser.parse_args()
    if args.action != "build" and args.board is None:
        parser.error("Choose an idle physical board with --board")
    if args.vector_counters and args.action != "operator":
        parser.error("--vector-counters is for operator only")
    work = args.work.resolve()
    if not PIPELINE.is_dir():
        parser.error("Run prepare.py and use the staged benchmarks/ascend_910c/attention.py")
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], text=True)
    if image_id.strip() != IMAGE_ID or digest(FROZEN / SHARED / "shared-s8.o") != BASELINE:
        raise ValueError("Check the deployed C8 image and baseline kernel")
    if args.action != "build":
        mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True)
        check_board(mapping, args.board)
    if args.action == "build":
        build(work)
    elif args.action == "operator":
        operator(work, args.board, check_build(work), args.vector_counters)
    else:
        e2e(work, args.board, check_build(work))


if __name__ == "__main__":
    main()
