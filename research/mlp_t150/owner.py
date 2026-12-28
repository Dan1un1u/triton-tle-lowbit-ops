"""TianGai owner entry point. Only developer arms import the live worktree."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIN = "381ec02e6f2d1e38a84e2226ea104cb825a0e5fe"
METRICS = ("prefill_s", "decode_s", "wall_s")
DEFAULTS = dict(
    tp_codec="cols3x4", columns=[768, 768, 512], tx_group=256, drain=64, gate_warps=8
)


def git(*argv):
    return subprocess.check_output(["git", *argv], cwd=ROOT)


@contextmanager
def frozen(profile=False):
    if subprocess.call(["git", "cat-file", "-e", PIN + "^{commit}"], cwd=ROOT):
        raise SystemExit(
            "Missing release history. Use a full clone or the owner bundle."
        )
    with tempfile.TemporaryDirectory(prefix="t150-source-") as directory:
        dst = Path(directory)
        subprocess.run(
            ["tar", "xf", "-"], cwd=dst, input=git("archive", PIN), check=True
        )
        if profile:
            # The trace observer lives outside the uninstrumented release tree.
            helper = "research/mlp_t150/graph_scopes.py"
            (dst / helper).write_bytes(
                git("show", "fbc1d30ace8943204136911c61b4405ea577ec8f:" + helper)
            )
        env = os.environ.copy()
        env["GIT_DIR"] = git("rev-parse", "--absolute-git-dir").decode().strip()
        env["GIT_WORK_TREE"] = str(dst)
        yield dst, env


def measures(rows):
    return dict(
        n=len(rows),
        hits=sum(x["correct"] for x in rows),
        reruns=sum(x["reruns"] for x in rows),
        **{m: st.mean(x[m] for x in rows) for m in METRICS},
    )


def rank_signatures(rec):
    result = {}
    for rank, meta in rec.get("ranks", {}).items():
        # Ignore path metadata. A fusion can add/remove symbols; do not require
        # a predefined symbol name or an unchanged number of launches.
        kernels = {}
        for entry in meta["jit"]:
            if entry["first_warmup"] or entry["graph_capture"]:
                signature = [
                    entry["sections"],
                    entry["first_warmup"],
                    entry["graph_capture"],
                ]
                kernels.setdefault(entry["name"], []).append(
                    json.dumps(signature, sort_keys=True)
                )
        result[rank] = {k: sorted(v) for k, v in kernels.items()}
    return result


def compare(records):
    if len({(s["devices"], s["shard"], s["action"]) for s in records}) != 1:
        raise ValueError(
            "This comparison requires the same board, shard and measurement boundary"
        )
    arms = {r["arm"]: r for r in records}
    if len(arms) != len(records):
        raise ValueError("Duplicate arm")
    summary = {"timing": {}}
    if records[0]["action"] in ("both", "tail"):
        tails = [r for r in records if r["arm"] in ("candidate", "x4")]
        for r in tails:
            if not r.get("tails") or any(not 0 <= t["l2"] < 0.01 for t in r["tails"]):
                raise ValueError("Missing or inaccurate Attention tail")
        summary["tail_ms"] = {
            r["arm"]: [t["median_ms"] for t in r["tails"]] for r in tails
        }
        if len(tails) == 2:
            a, b = arms["x4"], arms["candidate"]
            if [(t["rank"], t["layer"]) for t in a["tails"]] != [
                (t["rank"], t["layer"]) for t in b["tails"]
            ]:
                raise ValueError("Tail cases differ")
            summary["changed_attention"] = a["source"] != b["source"]
            summary["tail_sections_changed"] = [
                x["compiled"]["sections"] != y["compiled"]["sections"]
                for x, y in zip(a["tails"], b["tails"])
            ]
    if records[0]["action"] == "tail":
        return summary
    base = records[0]["rows"]
    keys = [(x["input_hash"], x["domain"]) for x in base]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Missing or duplicate requests")
    for arm, s in arms.items():
        if [(x["input_hash"], x["domain"]) for x in s["rows"]] != keys or s[
            "inputs"
        ] != records[0]["inputs"]:
            raise ValueError("Arm inputs differ")
        summary["timing"][arm] = measures(s["rows"])
    if "candidate" in arms and "x4" in arms:
        a, b = arms["x4"], arms["candidate"]
        summary["same_outputs"] = sum(
            x["output_hash"] == y["output_hash"] for x, y in zip(a["rows"], b["rows"])
        )
        summary["changed_sources"] = sorted(
            k
            for k in (set(a["files"]) | set(b["files"]))
            if a["files"].get(k) != b["files"].get(k)
        )
        left, right = map(rank_signatures, [a, b])
        if set(left) != set(right) or set(left) != {"0", "1"}:
            raise ValueError("Incomplete rank dispatch")
        for rank in left:
            if not left[rank] or not right[rank]:
                raise ValueError("No compiled kernels")
        summary["changed_kernels"] = {
            r: sorted(
                k
                for k in set(left[r]) | set(right[r])
                if left[r].get(k) != right[r].get(k)
            )
            for r in left
        }
        summary["changed_attention"] = a.get("source") != b.get("source")
        summary["changed_not_loaded"] = {
            rk: sorted(
                set(summary["changed_sources"]) & set(b["files"]) - set(data["loaded"])
            )
            for rk, data in b["ranks"].items()
        }
        if any(summary["changed_not_loaded"].values()):
            print("Check unused files on each rank:", summary["changed_not_loaded"])
        summary["saved_ms"] = {
            k: 1000 * (summary["timing"]["x4"][k] - summary["timing"]["candidate"][k])
            for k in METRICS
        }
    return summary


def aggregate(files):
    merged = {}
    shards = set()
    identity = {}
    seen = set()
    for f in files:
        report = json.loads(f.read_bytes())
        recs = report["records"]
        if not recs or any(s["action"] not in ("both", "model") for s in recs):
            raise ValueError("Only timed requests can be aggregated")
        compare(recs)
        shard = recs[0]["shard"]
        if shard in shards:
            raise ValueError("Duplicate shard")
        shards.add(shard)
        ids = {x["input_hash"] for x in recs[0]["rows"]}
        if seen & ids:
            raise ValueError("Repeated input")
        seen.update(ids)
        if merged and set(merged) != {a["arm"] for a in recs}:
            raise ValueError("Arm sets differ")
        for s in recs:
            key = s["arm"]
            if key != "candidate" and s["revision"] != PIN:
                raise ValueError("Control revision differs")
            fingerprint = tuple(
                s.get(k)
                for k in (
                    "mlp",
                    "source",
                    "codec",
                    "columns",
                    "drain",
                    "tx_group",
                    "gate_warps",
                    "platform",
                    "driver",
                )
            )
            if identity.setdefault(key, fingerprint) != fingerprint:
                raise ValueError("Candidate or control changed")
            merged.setdefault(key, []).extend(s["rows"])
    result = {k: measures(v) for k, v in merged.items()}
    if "bf16" in merged:
        for row in result.values():
            row["speed"] = {k: result["bf16"][k] / row[k] for k in METRICS}
    population = json.loads(git("show", PIN + ":research/pv_quant/stage_pairs.json"))
    expected = {
        row["values"]["block"]["input_hash"]: row["values"]["block"]["domain"]
        for row in population
    }
    if len(expected) != 384 or any(
        expected.get(r["input_hash"]) != r["domain"]
        for rows in merged.values()
        for r in rows
    ):
        raise ValueError("Request outside the sealed evaluation set")
    report = dict(
        complete=shards == set(range(6)) and seen == set(expected), results=result
    )
    print(json.dumps(report, indent=2))
    return report


def active_devices():
    # Device allocation can precede the first HBM allocation by a minute.
    # Read only the device mask, never the full container environment.
    ids = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
    if not ids:
        return set()
    fmt = '{{range .Config.Env}}{{if eq (index (split . "=") 0) "CUDA_VISIBLE_DEVICES"}}{{println .}}{{end}}{{end}}'
    masks = subprocess.run(
        ["docker", "inspect", "--format", fmt, *ids], capture_output=True, text=True
    )
    busy = set()
    for line in masks.stdout.splitlines():
        if line.startswith("CUDA_VISIBLE_DEVICES="):
            vals = line.split("=", 1)[1].strip().split(",")
            if len(vals) <= 2:
                busy.update(int(i.strip()) for i in vals if i.strip().isdigit())
    return busy


def idle_pairs(output, busy):
    free = set()
    for line in output.splitlines():
        fields = line.split(",")
        if len(fields) == 3 and all(w.strip().isdigit() for w in fields):
            i, mem, activity = map(int, fields)
            if mem < 128 and activity == 0 and i not in busy:
                free.add(i)
    return sorted(x // 2 for x in free if x % 2 == 0 and x + 1 in free)


@contextmanager
def reserve(board):
    import fcntl

    root = Path(
        os.environ.get("FLAGOS_T150_ROOT", "/data1/flagos-qwen3-tiangai150")
    ).resolve()
    locks = root / "reports" / ".t150-boards"
    if not root.is_dir():
        raise SystemExit("Check FLAGOS_T150_ROOT")
    locks.mkdir(parents=True, exist_ok=True)
    query = [
        "ixsmi",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    for choice in idle_pairs(
        subprocess.check_output(query, text=True), active_devices()
    ):
        if board is not None and choice != board:
            continue
        # No slot survives process exit. Other jobs need not use this wrapper.
        with (locks / str(choice)).open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if choice not in idle_pairs(
                subprocess.check_output(query, text=True), active_devices()
            ):
                continue
            yield choice
            return
    raise SystemExit("No free two-die board. Try again later or omit --board.")


def op_results(jobs, board, repeats):
    all_rows = []
    manifests = []
    for rank, job in enumerate(jobs):
        meta = json.loads((job / "manifest.json").read_bytes())
        rows = json.loads((job / "results/rows.json").read_bytes())
        assert int(meta["die"]) == board * 2 + rank and all(
            r["rank"] == rank for r in rows
        )
        assert rows and len({r["chunk"] for r in rows}) == len(rows)
        manifests.append(meta["source"])
        all_rows.extend(rows)
    assert len(jobs) == 2 and manifests[0] == manifests[1]
    assert all_rows and {
        (r["chunk"], r["layer"]) for r in all_rows if r["rank"] == 0
    } == {(r["chunk"], r["layer"]) for r in all_rows if r["rank"] == 1}
    results = {}
    for key in ("gate", "swiglu", "down", "gate_act", "act_down", "sorted"):
        label = "frozen" if key == "gate" else "dual_square"
        data = [r["bench"][key] for r in all_rows]
        for it in data:
            for name in ("vendor_fp16", label):
                assert len(it[name]["times"]) == repeats and 0 < it[name][
                    "ms"
                ] == st.median(it[name]["times"])
        base = st.mean(it["vendor_fp16"]["ms"] for it in data)
        dev = st.mean(it[label]["ms"] for it in data)
        results[key] = dict(
            vendor_fp16_ms=base, lowbit_ms=dev, speed=base / dev, lowbit_entry=label
        )
    return dict(
        board=board,
        repeats=repeats,
        measurements=len(all_rows),
        results=results,
        jobs=[j.name for j in jobs],
        source=manifests[0],
    )


def operator_job(cmd, env, cwd):
    with subprocess.Popen(
        cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, text=True
    ) as proc:
        path = None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("RUN_DIR "):
                path = Path(line.strip()[len("RUN_DIR ") :].rsplit(" DIE ", 1)[0])
        if proc.wait() or path is None:
            raise SystemExit("Operator replay failed")
    return path


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=[
            "reproduce",
            "develop",
            "panel",
            "capture",
            "ops",
            "profile",
            "summary",
        ],
    )
    p.add_argument("reports", nargs="*", type=Path)
    p.add_argument("--board", type=int)
    p.add_argument("--assets", type=Path)
    p.add_argument("--shard", type=int, choices=range(6), default=0)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--only", choices=("tail", "model", "both"), default=None)
    p.add_argument("--layers", default="0,24 1,47 0,36 1,16")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument(
        "--controls", choices=("none", "all", "native", "bf16", "block"), default=None
    )
    p.add_argument("--candidate-first", action="store_true")
    p.add_argument("--candidate-only", action="store_true")
    p.add_argument(
        "--sealed",
        action="store_true",
        help="Use the read-only release for diagnostics",
    )
    p.add_argument("--codec", dest="tp_codec")
    p.add_argument("--columns", type=lambda value: list(map(int, value.split(","))))
    p.add_argument("--tx-group", type=int, choices=(64, 128, 256, 512))
    p.add_argument("--drain", type=int, choices=(8, 16, 32, 64))
    p.add_argument("--gate-warps", type=int, choices=(1, 2, 4, 8, 16, 32))
    p.add_argument(
        "--expect",
        action="append",
        default=[],
        help="Require a live JIT symbol on both ranks",
    )
    p.add_argument("--replay", type=Path)
    p.add_argument("--chunks", default="0,1,2,3")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.command == "summary":
        if not args.reports:
            p.error("Supply one or more comparison.json files")
        return aggregate(args.reports)
    if args.reports:
        p.error("Unexpected positional arguments")
    timed = args.command in ("reproduce", "develop")
    if not timed and (
        args.controls or args.only or args.candidate_only or args.candidate_first
    ):
        p.error("Select either diagnostics or timed comparisons")
    if args.command != "develop" and (args.candidate_only or args.candidate_first):
        p.error("Use develop for candidate comparisons")
    if args.sealed and timed:
        p.error("Use reproduce for pinned timing")
    edits = {k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None}
    if args.command == "reproduce" or args.sealed:
        if edits or args.expect:
            p.error("The frozen recipe cannot be overridden")
    if args.command == "ops" and (edits or args.expect):
        p.error(
            "Independent operator timing uses the source files, not a TP pipeline override"
        )
    if args.output and args.output.exists():
        p.error("Choose a fresh output file")
    if args.rounds < 1:
        p.error("Positive repeats required")
    act = args.only or ("both" if timed else args.command)
    if act == "tail" and (args.expect or edits):
        p.error("Tail only runs Attention")
    if args.command == "reproduce":
        arms = ["x4"]
    elif args.command == "develop":
        arms = ["candidate"] if args.candidate_only else ["x4", "candidate"]
    else:
        arms = ["x4" if args.sealed else "candidate"]
    controls = args.controls or (
        "all" if args.command == "reproduce" and act != "tail" else "none"
    )
    if controls != "none":
        if act == "tail":
            p.error("Tail does not use model controls")
        arms = (["bf16", "native", "block"] if controls == "all" else [controls]) + arms
    if args.candidate_first or (args.command == "reproduce" and args.shard % 2):
        arms.reverse()
    cfg = dict(
        shard=args.shard,
        samples=args.samples if args.samples is not None else (3 if timed else 1),
        action=act,
        assets=str(args.assets.resolve()) if args.assets else None,
        rounds=args.rounds,
        layers=args.layers,
    )
    if not 1 <= cfg["samples"] <= 64 or (not timed and cfg["samples"] != 1):
        p.error("Use 1..64 requests or a single diagnostic request")
    records = []
    report = None
    with frozen(act == "profile") as (frozen_root, base_env), reserve(
        args.board
    ) as board:
        print("BOARD", board, "ORDER", arms, flush=True)
        for arm in arms:
            live = arm == "candidate"
            root, env = (
                (ROOT, os.environ.copy()) if live else (frozen_root, base_env.copy())
            )
            for k in ("T150_DEVELOPMENT_SHA", "PYTHONOPTIMIZE", "PYTHONPATH"):
                env.pop(k, None)
            revision = git("rev-parse", "HEAD").decode().strip() if live else PIN
            m = root / "research/mlp_t150"
            spec = dict(
                cfg,
                board=board,
                arm=arm,
                revision=revision,
                expect=args.expect if live else [],
                **{**DEFAULTS, **(edits if live else {})},
            )
            if args.command == "ops":
                if not args.replay:
                    p.error("--replay is the capture directory")
                jobs = []
                for rank in (0, 1):
                    jobs.append(
                        operator_job(
                            [
                                sys.executable,
                                "-Bu",
                                m / "micro_run.py",
                                "--board",
                                str(board),
                                "--rank",
                                str(rank),
                                "--replay",
                                args.replay.resolve(),
                                "--program",
                                "aligned_bench",
                                "--",
                                "--chunks",
                                args.chunks,
                                "--repeats",
                                str(args.rounds),
                            ],
                            env=env,
                            cwd=root,
                        )
                    )
                result = op_results(jobs, board, args.rounds)
                report = args.output or jobs[0] / "op_summary.json"
                report.parent.mkdir(parents=True, exist_ok=True)
                with report.open("x") as f:
                    json.dump(result, f, indent=2)
                print("OPS", result["results"])
                print("COMPLETE", report)
                return
            config = frozen_root / (arm + ".json")
            out = frozen_root / (arm + ".result")
            config.write_text(json.dumps(spec))
            subprocess.run(
                [sys.executable, "-Bu", m / "payload.py", config, out],
                cwd=root,
                env=env,
                check=True,
            )
            rec = json.loads(out.read_bytes())
            records.append(rec)
            if act in ("profile", "capture"):
                folder = (
                    Path(
                        os.environ.get(
                            "FLAGOS_T150_ROOT", "/data1/flagos-qwen3-tiangai150"
                        )
                    ).resolve()
                    / "reports"
                    / rec["artifacts"]
                )
                if act == "capture":
                    if any(not list(folder.glob(f"input-r{rk}-*.pt")) for rk in (0, 1)):
                        raise ValueError("Missing real route inputs")
                    print("REPLAY", folder)
                else:
                    for rank in (0, 1):
                        trace = folder / f"kernel-rank{rank}.json"
                        if not trace.is_file() or not trace.stat().st_size:
                            raise ValueError(f"Missing device trace for rank {rank}")
                        print("TRACE", trace)
            if report is None:
                parent = (
                    Path(
                        os.environ.get(
                            "FLAGOS_T150_ROOT", "/data1/flagos-qwen3-tiangai150"
                        )
                    ).resolve()
                    / "reports"
                    / rec["run"]
                )
                report = args.output or parent / "comparison.json"
                report.parent.mkdir(parents=True, exist_ok=True)
            if rec.get("rows"):
                print("RESULT", arm, measures(rec["rows"]), flush=True)
        summary = compare(records)
        with report.open("x") as f:
            json.dump(
                dict(records=records, summary=summary), f, indent=2, allow_nan=False
            )
        if "changed_kernels" in summary:
            print(
                "CHANGED", summary["changed_kernels"], "SAVED_MS", summary["saved_ms"]
            )
            if (
                not all(summary["changed_kernels"].values())
                and not summary["changed_attention"]
            ):
                print(
                    "No two-rank compiled change detected. Check the active sources or dispatch before attributing a speedup."
                )
        print("COMPLETE", report, flush=True)


if __name__ == "__main__":
    main()
