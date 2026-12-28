"""Launch an isolated replay with the locked platform and read-only snapshots."""

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess

from run import BASE, HERE, hf, save, digest, site, SOURCES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--board", type=int)
    p.add_argument("--rank", type=int, choices=[0, 1], default=0)
    p.add_argument(
        "--replay",
        required=True,
        type=Path,
        help="diagnostic output with input-r*-c*-l*.pt",
    )
    p.add_argument("--program", default="micro")
    p.add_argument("--native-alloc", action="store_true")
    p.add_argument(
        "--tp", action="store_true", help="two-rank diagnostic in one physical board"
    )
    p.add_argument(
        "--counters",
        action="store_true",
        help="ixkn diagnostic. Use an individual launch only.",
    )
    p.add_argument("--counter-kernels")
    p.add_argument(
        "--counter-scope", default="detailed", choices=["default", "detailed", "full"]
    )
    p.add_argument("options", nargs=argparse.REMAINDER)
    args = p.parse_args()
    args.assets = None
    root, runtime, pair, env = site(args)
    die = pair if args.tp else pair.split(",")[args.rank]
    replay = args.replay.resolve(strict=True)
    assert replay.is_dir() and list(replay.glob(f"input-r{args.rank}-*.pt"))
    job = root / "reports" / ("mlpop-" + secrets.token_hex(6))
    tree = job / "repo"
    out = job / "results"
    out.mkdir(parents=True, mode=0o700)
    print("RUN_DIR", job, "DIE", die, flush=True)
    hf.export(tree)
    folder = tree / "research/mlp_t150"
    folder.mkdir(parents=True, exist_ok=True)
    for f in HERE.glob("*.py"):
        shutil.copyfile(f, folder / f.name)
    for f in (HERE / "extensions").glob("*.py"):
        if (
            not f.stem.isidentifier()
            or (folder / f.name).exists()
            or (tree / "qwen3_int8" / f.name).exists()
        ):
            raise ValueError("Use a unique extension name: " + f.name)
        shutil.copyfile(f, folder / f.name)
    for f in SOURCES:
        shutil.copyfile(BASE / f, tree / f)
    lock = tree / "backends/tiangai150/baselines/qwen3-30b-20261204/runtime-lock.json"
    image = json.loads(lock.read_bytes())["runtime"]["base_image"]
    assert args.program.isidentifier() and (folder / (args.program + ".py")).exists()
    prefix = []
    if args.counters:
        prefix = [
            "ixkn-cli",
            "--set",
            args.counter_scope,
            "--profile-from-start",
            "off",
            "--cache-control",
            "none",
            "--log-file",
            "/reports/counters.txt",
        ]
        if args.counter_kernels:
            prefix.extend(("-k", args.counter_kernels))
    payload = [
        "python3",
        "-Bu",
        f"/work/research/mlp_t150/{args.program}.py",
        "--rank",
        str(args.rank),
    ]
    payload.extend(args.options[1:] if args.options[:1] == ["--"] else args.options)
    hashes = {
        str(x.relative_to(tree)): digest(x)
        for x in list(folder.glob("*.py")) + [tree / f for f in SOURCES]
    }
    save(
        job / "manifest.json",
        dict(
            image=image,
            native_alloc=args.native_alloc,
            source=hashes,
            argv=prefix + payload,
            rank=args.rank,
            die=die,
            replay=replay.name,
            head=os.getenv("T150_DEVELOPMENT_SHA")
            or subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=BASE, text=True
            ).strip(),
        ),
    )
    hf.choose(int(die.split(",")[0]) // 2)
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network",
        "none",
        "--privileged",
        "--shm-size",
        "4g",
        "--name",
        "flagos-t150-" + job.name,
        "--workdir",
        "/work",
        "-v",
        f"{tree}:/work:ro",
        "-v",
        f"{replay}:/fixtures:ro",
        "-v",
        f"{out}:/reports",
        "-v",
        env["FLAGOS_T150_OVERLAY"] + ":/vllm-stack:ro",
        "-e",
        "CUDA_VISIBLE_DEVICES=" + die,
        "-e",
        "USE_FLAGGEMS=0",
        "-e",
        "USE_FLAGTUNE=0",
        "-e",
        "FLAGTREE_BACKEND=iluvatar",
        "-e",
        "OMP_NUM_THREADS=6",
        "-e",
        "MKL_NUM_THREADS=6",
        "-e",
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:{not args.native_alloc}",
        "--entrypoint",
        "/bin/bash",
        image,
        "-lc",
        'export PYTHONPATH=/vllm-stack:/work/qwen3_int8:/work/research/pv_quant:/work:$PYTHONPATH; exec "$@"',
        "mlp",
        *prefix,
        *payload,
    ]
    with (job / "run.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in proc.stdout:
            log.write(line)
            if line.startswith(("MLP ", "RESULT ", "CHECK ", "WARN ", "IXKN ")):
                print(line.rstrip(), flush=True)
        rc = proc.wait()
    if rc:
        raise SystemExit(f"replay failed ({rc}), see {job}/run.log")


if __name__ == "__main__":
    main()
