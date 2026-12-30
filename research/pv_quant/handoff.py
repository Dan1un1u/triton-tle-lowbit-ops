"""TianGai full_block127. Only copy candidate kernel inputs from a developer checkout."""

import argparse
import hashlib
import json
import os
import runpy
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import stage_audit as audit
import stage_eval
import r4_overlay

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Same kernels as fe3b231, with the layer coverage assertion derived from policy.
PIN = "790df978bdcc72d5b450148edadf7f5a07581398"
EDITABLE = ("online", "block_v", "pv_policy", "pv_runtime", "schedule", "short", "head")
ORDER = (
    "bf16 native block",
    "native block bf16",
    "block bf16 native",
    "bf16 block native",
    "block native bf16",
    "native bf16 block",
)
FIXTURES = "8ac7b4e4787e8db9ba62ddebdb7141b60875027ec4b9414ba4b5155d60403ea6"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(folder):
    # A main-only or squash clone may not have the separate handoff history.
    # Never use HEAD as a substitute for the pinned tree.
    root = Path(os.getenv("FLAGOS_T150_ROOT", "/data1/flagos-qwen3-tiangai150"))
    bundle = Path(
        os.getenv(
            "T150_HANDOFF_BUNDLE", root / "baselines/t150-block127-v1/handoff.bundle"
        )
    )
    with tempfile.TemporaryDirectory() as temp:
        repo = REPO
        if subprocess.run(
            ["git", "cat-file", "-e", PIN + "^{commit}"],
            cwd=repo,
            stderr=subprocess.DEVNULL,
        ).returncode:
            if not bundle.is_file():
                raise SystemExit(
                    "Missing pinned history. Fetch the handoff tag or set T150_HANDOFF_BUNDLE."
                )
            repo = Path(temp) / "snapshot.git"
            subprocess.run(
                ["git", "clone", "--quiet", "--bare", str(bundle.resolve()), str(repo)],
                check=True,
            )
        data = subprocess.check_output(["git", "archive", PIN], cwd=repo)
    folder.mkdir()
    subprocess.run(["tar", "xf", "-"], cwd=folder, input=data, check=True)


def board_pair(lines, board):
    idle = set()
    for line in lines.splitlines():
        cols = line.split(",")
        if len(cols) == 3 and cols[0].strip().isdigit():
            i, used, busy = map(int, cols)
            if used < 128 and busy == 0:
                idle.add(i)
    for i in sorted(idle):
        if i % 2 == 0 and i + 1 in idle and (board is None or board == i // 2):
            return f"{i},{i + 1}"
    raise SystemExit("No idle die pair on the requested board")


def choose(board):
    out = subprocess.check_output(
        [
            "ixsmi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return board_pair(out, board)


def build(job, arm, env, args):
    # Freeze the model, evaluator, numerical reference and controls in both modes.
    repo = job / "repo"
    export(repo)
    src = repo / "research/pv_quant"
    bench = repo / "backends/tiangai150/baselines/qwen3-30b-20261204"
    env["FLAGOS_T150_BENCH_DATA"] = str(bench)
    tree = repo
    if arm == "bf16":
        subprocess.run(
            ["tar", "xzf", bench / "profiling-sources.tar.gz", "bf16-prefill"],
            cwd=job,
            check=True,
        )
        tree = job / "bf16-prefill"
    dst = tree / "qwen3_int8"
    custom = arm in ("block", "candidate")
    r4 = arm == "candidate" and getattr(args, "mode", None) == "compare-r4"
    meta = {}
    if custom:
        changed = []
        for name in EDITABLE:
            file = name + ".py"
            if (
                arm == "candidate"
                and not r4
                and digest(HERE / file) != digest(src / file)
            ):
                shutil.copyfile(HERE / file, src / file)
                changed.append(file)
            shutil.copyfile(src / file, dst / file)
        if arm == "candidate" and not r4 and not changed:
            raise SystemExit("No candidate change in " + ", ".join(EDITABLE))
        for name in ("screen", "signed_elf", "verify_online"):
            shutil.copyfile(src / (name + ".py"), dst / (name + ".py"))
        # Record ELF code separately from binary paths and debug metadata.
        runtime = dst / "pv_runtime.py"
        text = runtime.read_text()
        marker = '"hash": hashlib.sha256(obj.asm["cubin"]).hexdigest(),'
        if text.count(marker) != 1:
            raise ValueError("Update the ELF audit for this candidate before running")
        runtime.write_text(
            text.replace(
                marker,
                marker
                + '\n            "sections": __import__("signed_elf").sections(obj.asm["cubin"]),',
            )
        )
        subprocess.run(
            [sys.executable, src / "inject_ab.py", "frozen,full_block127"],
            cwd=job,
            env=env,
            check=True,
        )
        meta.update(
            changed=changed, source={s: digest(dst / (s + ".py")) for s in EDITABLE}
        )
        # Evaluate the plan from the very same files as the worker.
        resolve = runpy.run_path(str(dst / "pv_policy.py"))["resolve"]
        plan = {
            (n, i): resolve("block127", i, int(n))
            for n in audit.CHUNKS
            for i in range(48)
        }
        hits = Counter(f"{tier}_{n}" for (n, i), tier in plan.items())
        fits = len({i for (n, i), tier in plan.items() if tier not in ("fast", "bfp")})
        if arm == "block" or r4:
            assert hits == audit.HITS and fits == 47
        if not fits or hits["fast_8192"] != 48:
            raise ValueError("Preserve first-chunk causality and mixed PV coverage")
        meta.update(hits=hits, fits=fits)
        shutil.copyfile(HERE / "handoff_tail.py", dst / "handoff_tail.py")
    if args.only != "tail":
        shutil.copyfile(src / "stage_qa.py", dst / "stage_qa.py")
        shutil.copyfile(HERE / "recall.py", dst / "stage_lookup.py")
        shutil.copyfile(HERE / "stage_eval.py", dst / "stage_eval.py")
        stage_eval.prepare(args.assets, args.shard, dst, args.samples)
        stage_eval.install(dst, custom)
        if r4:
            env["T150_DOWN_DIR"] = str(args.weights / args.rotation)
            meta["r4"] = r4_overlay.attach(dst, args.rotation)
            meta["rotation"] = args.rotation
    meta["driver"] = digest(dst / "bench_vllm_graph_32k.py")
    save(job / "sources.json", meta)
    return tree, meta


def tail(tree, env, args, job):
    image = json.loads(
        (Path(env["FLAGOS_T150_BENCH_DATA"]) / "runtime-lock.json").read_bytes()
    )["runtime"]["base_image"]
    first = env["FLAGOS_T150_DEVICES"].split(",")[0]
    choose(int(first) // 2)
    specs = args.layers.split()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--pull=never",
        "--privileged",
        "--shm-size",
        "4g",
        "--workdir",
        "/work",
        "-v",
        f"{tree}:/work:ro",
        "-v",
        f"{args.assets}/fixtures:/fixtures:ro",
        "-v",
        env["FLAGOS_T150_OVERLAY"] + ":/vllm-stack:ro",
        "-e",
        "CUDA_VISIBLE_DEVICES=" + first,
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
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "--entrypoint",
        "/bin/bash",
        image,
        "-lc",
        'export PYTHONPATH=/vllm-stack:/work/qwen3_int8:/work:$PYTHONPATH; exec python3 -B -u /work/qwen3_int8/handoff_tail.py "$@"',
        "tail",
        str(args.rounds),
        *specs,
    ]
    log = job / "tail.log"
    with log.open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    rows = [
        json.loads(s[5:]) for s in log.read_text().splitlines() if s.startswith("TAIL ")
    ]
    assert [f"{r['rank']},{r['layer']}" for r in rows] == specs and rows
    assert all(
        0 <= r["l2"] < 0.01 and len(r["samples_ms"]) == args.rounds for r in rows
    )
    save(job / "tail.json", rows)
    print(
        job.name,
        "tail",
        [(round(r["median_ms"], 3), r["l2"]) for r in rows],
        flush=True,
    )
    return rows


def audit_kernels(samples, tails):
    # The floating protection path may produce distinct binaries per process.
    # Require stability per rank and cross-rank identity for every mixed PV kernel.
    compiled = {}
    for sample in samples:
        assert sorted(w["rank"] for w in sample["workers"]) == [0, 1]
        for worker in sample["workers"]:
            rank = str(worker["rank"])
            objects = worker["pv_trial"]["kernels"]
            expected = {
                f"full_block127_{ctx}_torch.bfloat16_{tier}"
                for key in worker["pv_trial"]["physical"]
                for tier, ctx in [key.rsplit("_", 1)]
            }
            assert objects and set(objects) == expected
            assert objects == compiled.setdefault(rank, objects)
            for row in tails:
                assert (
                    objects[row["kernel"]]["sections"] == row["compiled"]["sections"]
                ), row["kernel"]
    assert set(compiled["0"]) == set(compiled["1"])
    for key, obj in compiled["0"].items():
        if not key.endswith("_fast"):
            assert obj["sections"] == compiled["1"][key]["sections"], key
    return compiled


def model(tree, env, args, job, arm, meta, tails):
    custom = arm in ("block", "candidate")
    env.update(
        FLAGOS_PROFILE_QUANT=str(int(arm != "bf16")),
        FLAGOS_PROFILE_PORTABLE=str(int(custom)),
    )
    if custom:
        env.update(
            USE_FLAGGEMS="0",
            FLAGOS_PREFILL_RECORD_GUARD="1",
            FLAGOS_T150_PREFILL_TILE="256x128",
            FLAGOS_T150_SPECIALIZED_PREFILL="1",
            FLAGOS_T150_SPECIALIZED_DECODE="1",
            FLAGOS_T150_SPECIALIZED_MOE="1",
            FLAGOS_T150_TRANSPOSED_V="1",
        )
    else:
        env["FLAGOS_T150_ATTENTION"] = "prefill-decode"
        if arm == "bf16":
            env["FLAGOS_T150_FLOAT_MOE"] = "1"
    tag = job.name
    data = job.parent.parent / tag / "requests.json"
    if data.parent.exists():
        raise FileExistsError(data.parent)
    cmd = [
        "bash",
        job / "repo/qwen3_int8/run_t150_portable.sh",
        tree,
        tag,
        "float-profile" if arm == "bf16" else "bench",
        "--warmup",
        "2",
        "--repeats",
        str(args.samples),
    ]
    subprocess.run(cmd, env=env, cwd=job, check=True)
    name = "flagos-t150-" + tag
    rc = int(subprocess.check_output(["docker", "wait", name]))
    with (job / "run.log").open("w") as f:
        subprocess.run(
            ["docker", "logs", name], stdout=f, stderr=subprocess.STDOUT, check=True
        )
    subprocess.run(["docker", "rm", name], check=True)
    if rc:
        raise SystemExit(f"Model failed. See {job}/run.log")
    logical = "block" if custom else arm
    rows = audit.audit(
        job.parent,
        args.shard,
        logical,
        "-dev" if arm == "candidate" else "",
        args.samples,
        meta.get("hits"),
        meta.get("fits"),
    )
    if custom:
        requests = json.loads(data.read_bytes())
        r4_overlay.audit_down(requests, meta.get("rotation"))
        samples = requests["samples"]
        by_rank = audit_kernels(samples, tails)
        save(job / "kernels.json", by_rank)
    return rows


def revision():
    # git archive substitutes the source commit when deploying a single directory.
    marker = HERE / "revision.txt"
    if marker.exists():
        sha = marker.read_text().strip()
        if len(sha) == 40 and all(c in "0123456789abcdef" for c in sha):
            return sha
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reproduce", "develop", "compare-r4"))
    parser.add_argument("--rotation", choices=r4_overlay.ROTATIONS)
    parser.add_argument(
        "--weights", type=Path, help="Parent of per-rotation Down shard folders"
    )
    parser.add_argument(
        "--board", type=int, help="Physical board. Default: first idle pair"
    )
    parser.add_argument("--shard", type=int, choices=range(len(ORDER)), default=0)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--layers", default="0,24 1,47 0,36 1,16")
    parser.add_argument("--only", choices=("tail", "model", "both"), default="both")
    parser.add_argument("--candidate-first", action="store_true")
    root = Path(
        os.getenv("FLAGOS_T150_ROOT", "/data1/flagos-qwen3-tiangai150")
    ).resolve()
    parser.add_argument(
        "--assets", type=Path, default=root / "baselines/t150-block127-v1"
    )
    args = parser.parse_args()
    if not __debug__ or not 1 <= args.samples <= 64 or args.rounds < 1:
        parser.error("Enable assertions, specify 1..64 samples and positive rounds")
    if args.mode == "compare-r4":
        if not args.weights or not args.rotation or args.only == "tail":
            parser.error(
                "compare-r4 needs --weights DIR --rotation NAME and an end-to-end run"
            )
        args.weights = args.weights.resolve()
        if "," in str(args.weights):
            parser.error("Weight path cannot contain a comma")
        for idx in range(48):
            for rank in (0, 1):
                shard = args.weights / args.rotation / f"{idx}-{rank}.pt"
                if not shard.is_file():
                    parser.error(f"Missing R4 shard: {shard}")
    elif args.rotation or args.weights:
        parser.error("R4 options are only used by compare-r4")
    args.assets = args.assets.resolve()
    if args.only != "model":
        if digest(args.assets / "fixtures.sha256") != FIXTURES:
            raise ValueError("Unknown tail fixture manifest")
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "fixtures.sha256"],
            cwd=args.assets,
            check=True,
        )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("PV_", "FLAGOS_", "VLLM_", "USE_FLAGGEMS", "PYTHONOPTIMIZE")
        )
    }
    runtime = Path(
        os.getenv(
            "FLAGOS_T150_RUNTIME", root / "baselines/qwen3-30b-tiangai150-20261204"
        )
    ).resolve()
    devices = choose(args.board)
    env.update(
        FLAGOS_T150_ROOT=str(root),
        FLAGOS_T150_DEVICES=devices,
        FLAGOS_T150_OVERLAY=str(runtime / "overlay/site"),
    )
    arms = (
        ORDER[args.shard].split()
        if args.mode == "reproduce"
        else ["block", "candidate"]
    )
    if args.candidate_first and args.mode != "reproduce":
        arms.reverse()
    if args.only == "tail":
        arms = [a for a in arms if a not in ("native", "bf16")]
    work = root / "reports" / ("block127-" + secrets.token_hex(6))
    work.mkdir(mode=0o700)
    print("RUN_DIR", work, "DIES", devices, flush=True)
    manifest = {
        "mode": args.mode,
        "rotation": args.rotation,
        "head": revision(),
        "snapshot": PIN,
        "devices": devices,
        "shard": args.shard,
        "order": arms,
        "samples": args.samples,
        "only": args.only,
    }
    save(work / "manifest.json", manifest)
    jobs = {}
    for arm in arms:
        suffix = "block-dev" if arm == "candidate" else arm
        job = work / f"{work.name}-{args.shard}-{suffix}"
        job.mkdir()
        run_env = env.copy()
        tree, meta = build(job, arm, run_env, args)
        jobs[arm] = (tree, run_env, args, job, arm, meta)
    first = next(iter(jobs.values()))
    subprocess.run(
        [
            sys.executable,
            first[3] / "repo/backends/tiangai150/tools/verify-runtime.py",
            first[1]["FLAGOS_T150_BENCH_DATA"],
            runtime,
            root,
        ],
        check=True,
    )
    tails = {}
    if args.only != "model":
        for arm, (tree, e, _, job, _, _) in jobs.items():
            if arm in ("block", "candidate"):
                tails[arm] = tail(tree, e, args, job)
    rows = {}
    if args.only != "tail":
        for arm, params in jobs.items():
            rows[arm] = model(*params, tails.get(arm, []))
        assert all(
            len({(r["input_hash"], r["domain"]) for r in group}) == 1
            for group in zip(*rows.values())
        )
        save(work / "rows.json", rows)
        frozen = json.loads((HERE / "stage_pairs.json").read_bytes())
        approved = {
            r["values"]["block"]["input_hash"]: r["values"]["block"]["domain"]
            for r in frozen
            if r["board"] == args.shard
        }
        assert all(approved[r["input_hash"]] == r["domain"] for r in rows["block"])
    summary = {
        a: dict(
            {k: statistics.mean(r[k] for r in rows[a]) for k in audit.TIMES},
            correct=sum(r["correct"] for r in rows[a]),
            reruns=sum(r["reruns"] for r in rows[a]),
        )
        for a in rows
    }
    if args.mode != "reproduce":
        proof = {}
        if tails:
            proof["tail_changes"] = [
                r["kernel"]
                for r, c in zip(tails["block"], tails["candidate"])
                if r["compiled"]["sections"] != c["compiled"]["sections"]
            ]
        if rows:
            kernels = {
                a: json.loads((v[3] / "kernels.json").read_bytes())
                for a, v in jobs.items()
            }

            def signatures(arm):
                return {
                    k: v["sections"]
                    for k, v in kernels[arm]["0"].items()
                    if not k.endswith("_fast")
                }

            old, new = signatures("block"), signatures("candidate")
            proof["model_changes"] = sorted(
                k for k in set(old) | set(new) if old.get(k) != new.get(k)
            )
        save(work / "comparison.json", proof)
        if args.mode == "compare-r4":
            assert not any(proof.values()), "R4 must preserve the pinned PV kernels"
            assert jobs["block"][5]["source"] == jobs["candidate"][5]["source"]
            proof.update(rotation=args.rotation, down_calls_per_rank=192)
            save(work / "comparison.json", proof)
        elif not any(proof.values()):
            print(
                "No compiled PV main-kernel change. Check stage-only edits before attributing speed."
            )
    if rows:
        ratios = {}
        for base, alt in (
            [("block", "candidate")]
            if args.mode != "reproduce"
            else [("bf16", "block"), ("native", "block")]
        ):
            ratios[alt + "_vs_" + base] = {
                k: summary[base][k] / summary[alt][k] for k in audit.TIMES
            }
        save(work / "speedups.json", ratios)
    save(work / "summary.json", summary)
    print("COMPLETE", work, summary, flush=True)


if __name__ == "__main__":
    main()
