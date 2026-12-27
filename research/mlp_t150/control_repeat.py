"""Test repeated natural generation inside one engine. No repeated input counts as a new case."""

import argparse
from collections import Counter
import json
import secrets
import subprocess
import sys
from pathlib import Path
from run import site, save, hf, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--board", type=int)
    p.add_argument("--shard", type=int, choices=range(6), default=0)
    p.add_argument("--assets", type=Path)
    p.add_argument("--arms", default="native,bf16,block")
    p.add_argument("--locate", action="store_true", help="diagnostic only, native W8A8")
    p.add_argument(
        "--separate",
        action="store_true",
        help="diagnostic only, force out-of-place Prefill RoPE",
    )
    args = p.parse_args()
    if args.separate:
        assert not args.locate and set(args.arms.split(",")) <= {"native", "bf16"}
    if args.locate:
        assert args.arms == "native"
    args.only = "model"
    root, runtime, devices, env = site(args)
    board = int(devices.split(",")[0]) // 2
    work = root / "reports" / ("mlp-self-" + secrets.token_hex(6))
    work.mkdir(mode=0o700)
    print("RUN_DIR", work, "DIES", devices, flush=True)
    result = {"devices": devices, "shard": args.shard, "arms": {}}
    seen = None
    for name in args.arms.split(","):
        assert name in ("bf16", "native", "block")
        job = work / f"{work.name}-{args.shard}-{name}"
        job.mkdir()
        opts = env.copy()
        args.samples = 64
        tree, meta = hf.build(job, name, opts, args)
        if args.locate:
            from instrument_control import instrument

            result["instrumented"] = instrument(tree)
        if args.separate:
            from instrument_control import separate

            result.setdefault("separate", {})[name] = separate(tree)
        path = tree / "qwen3_int8/stage_inputs.json"
        rows = json.loads(path.read_bytes())
        group = [
            v
            for key in ("hotpot", "lookup", "squad")
            for v in [r for r in rows if r[0] == key][:2]
        ]
        assert len(group) == 6
        # Two immediate identical requests; the third occurrence is separated by others.
        loop = [r for r in group for _ in range(2)] + group
        if args.locate:
            loop = loop[:8]
        args.samples = len(loop)
        path.write_text(json.dumps(loop))
        subprocess.run(
            [
                sys.executable,
                job / "repo/backends/tiangai150/tools/verify-runtime.py",
                opts["FLAGOS_T150_BENCH_DATA"],
                runtime,
                root,
            ],
            check=True,
        )
        assert hf.choose(board) == devices
        recs = hf.model(tree, opts, args, job, name, meta, [])
        if args.separate:
            from instrument_control import check_separate

            result.setdefault("counts", {})[name] = check_separate(
                work.parent / job.name, len(recs)
            )
        if args.locate:
            rdir = work.parent / job.name
            info = {
                str(rank): json.loads((rdir / f"stability-r{rank}.json").read_bytes())
                for rank in (0, 1)
            }
            changes = json.loads((rdir / "token-changes.json").read_bytes())
            assert len(changes) == 4 and len(info["0"]) == len(info["1"]) == 4
            for j, (u, v) in enumerate(zip(recs[::2], recs[1::2])):
                assert u["input_hash"] == v["input_hash"] and (
                    (changes[j] is None) == (u["output_hash"] == v["output_hash"])
                )
            result.update(
                first_token_change=changes,
                marks=info,
                input_digests=[u["input_hash"] for u in recs[::2]],
                replay_count=127 * len(recs),
            )
            save(work / "location.json", result)
            return
        h = [r["input_hash"] for r in recs]
        if seen is None:
            seen = h
        assert seen == h and sorted(Counter(h).values()) == [3] * 6
        grouped = []
        for i in range(6):
            row = [recs[j] for j in (2 * i, 2 * i + 1, i + 12)]
            assert len({u["input_hash"] for u in row}) == 1
            grouped.append(
                dict(
                    domain=row[0]["domain"],
                    input_hash=row[0]["input_hash"],
                    outputs=[v["output_hash"] for v in row],
                    answers=[v["answer_sha"] for v in row if "answer_sha" in v],
                    correct=[v["correct"] for v in row],
                    fields=[v.get("fields") for v in row],
                )
            )
        data = work.parent / job.name / "requests.json"
        result["arms"][name] = dict(
            samples=args.samples,
            shapes=[32768, 128, 8192],
            manifest=digest(data),
            graph_per_rank=127 * args.samples,
            groups=grouped,
            adjacent=sum(u["outputs"][0] == u["outputs"][1] for u in grouped),
            triplet=sum(len(set(u["outputs"])) == 1 for u in grouped),
        )
        save(work / "repeat.json", result)
        print(
            "COMPLETE",
            name,
            result["arms"][name]["adjacent"],
            result["arms"][name]["triplet"],
            flush=True,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("require assertions")
    main()
