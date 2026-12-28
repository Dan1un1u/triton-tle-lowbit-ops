"""Single-arm runner for a clean X4 export or the current worktree. Python 3.8+."""

import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import run as mlp
from run import BASE, hf, save, digest
from panel_report import analyze

DEFAULT = (768, 768, 512)


def columns(text):
    widths = tuple(map(int, text.split(",")))
    if (
        len(widths) not in (2, 3)
        or sum(widths) != 2048
        or any(w <= 0 or w % 256 for w in widths)
    ):
        raise argparse.ArgumentTypeError(
            "Down requires two or three positive 256-column stripes totalling 2048"
        )
    return widths


def setup(args):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    args.columns = columns(",".join(map(str, args.columns)))
    if args.tp_codec not in mlp.tp_modes.COLUMNS:
        raise ValueError("Available column codecs: " + ", ".join(mlp.tp_modes.COLUMNS))
    if not 1 <= args.samples <= 64 or args.rounds < 1:
        raise ValueError("Use 1 to 64 requests per shard and positive graph repeats")
    if any(2 * x % args.tx_group for x in args.columns[:-1]):
        raise ValueError("Transfer groups must cover every stripe exactly")
    if args.tx_group > min(args.columns[:-1]):
        raise ValueError("The transfer group cannot exceed a stripe")
    args.variant = "dual_square"
    args.paired = args.placement_log = False
    args.decode = "down"
    args.topk = "both"
    args.split_router = args.window = args.decode_packet = True
    args.gate_silu = "boundary"
    args.act = "exact"
    args.only = "tail" if args.action == "tail" else "model"
    args.panel = args.action == "panel"
    args.capture = args.action == "capture"
    args.profile = args.action == "profile"
    if args.action in ("panel", "capture", "profile") and args.samples != 1:
        raise ValueError("Diagnostics run on one request only")
    if args.assets:
        args.assets = args.assets.resolve(strict=True)
    return args


def execute(args):
    args = setup(args)
    root, runtime, dies, env = mlp.site(args)
    if not args.assets.is_dir():
        raise FileNotFoundError(
            "Supply --assets pointing at the stage fixtures and fresh1 inputs"
        )
    work = root / "reports" / ("x4-" + secrets.token_hex(6))
    work.mkdir(mode=0o700)
    print("RUN_DIR", work, "DIES", dies, flush=True)
    custom = args.arm in ("x4", "candidate")
    if custom:
        args.owner_sources = mlp.SOURCES
    key = "block-dev" if custom else args.arm
    job = work / f"{work.name}-{args.shard}-{key}"
    job.mkdir()
    tree, meta = hf.build(job, "candidate" if custom else key, env, args)
    spec = dict(
        arm=args.arm,
        action=args.action,
        devices=dies,
        shard=args.shard,
        samples=args.samples,
        revision=args.revision,
        source=meta.get("source"),
        plan=meta.get("hits"),
        run=work.name,
        platform=hf.PIN,
    )
    if custom:
        spec.update(
            columns=args.columns,
            tx_group=args.tx_group,
            drain=args.drain,
            gate_warps=args.gate_warps,
            codec=args.tp_codec,
        )
    save(work / "config.json", spec)
    subprocess.run(
        [
            sys.executable,
            job / "repo/backends/tiangai150/tools/verify-runtime.py",
            env["FLAGOS_T150_BENCH_DATA"],
            runtime,
            root,
        ],
        check=True,
    )
    tails = []
    if args.action in ("tail", "both") and custom:
        if digest(args.assets / "fixtures.sha256") != hf.FIXTURES:
            raise ValueError("The tail fixture manifest does not match this evaluation")
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "fixtures.sha256"],
            cwd=args.assets,
            check=True,
        )
        tails = hf.tail(tree, env, args, job)
        spec["tails"] = tails
        save(work / "summary.json", spec)
        if args.action == "tail":
            return spec
    if args.action == "tail":
        raise ValueError("tail requires x4 or candidate")
    if custom:
        info = mlp.overlay(tree, args, job)
        spec["mlp"] = info["source_id"]
        spec["files"] = {**info["sources"], **info["extensions"]}
    spec["inputs"] = digest(tree / "qwen3_int8/stage_inputs.json")
    save(work / "config.json", spec)
    if hf.choose(int(dies.split(",")[0]) // 2) != dies:
        raise RuntimeError("Selected board changed")
    dispatch = "candidate" if custom else key
    rows = hf.model(tree, env, args, job, dispatch, meta, tails)
    assert len(rows) == len({x["input_hash"] for x in rows}) == args.samples
    approved = {
        x["values"]["block"]["input_hash"]: x["values"]["block"]["domain"]
        for x in json.loads((BASE / "research/pv_quant/stage_pairs.json").read_bytes())
    }
    assert all(approved[x["input_hash"]] == x["domain"] for x in rows)
    spec["rows"] = rows
    report = job.parent.parent / job.name
    spec["artifacts"] = report.name
    if custom:
        mlp.check(job, info, args.samples)
        dispatch = json.loads((job / "dispatch.json").read_bytes())
        spec["ranks"] = dispatch
        spec["attention"] = json.loads((job / "kernels.json").read_bytes())
        for rk, d in dispatch.items():
            used = [j for j in d["jit"] if j["first_warmup"] or j["graph_capture"]]
            missing = set(args.expect) - {j["name"] for j in used}
            if missing:
                raise ValueError(f"rank {rk} missing requested kernels {missing}")
            if args.arm == "x4":
                check_release(used, args)
        if args.panel:
            stats = analyze(
                [
                    json.loads((report / f"panel-r{rk}.json").read_bytes())
                    for rk in range(2)
                ]
            )
            save(work / "panel.json", stats)
            tp = stats["tp"]
            spec["l2"] = tp["torch_chain"]["max_layer_l2"]
            spec["changed_tp"] = tp["uncompressed_candidate"]["changed_one_rank"]
            print("PANEL", spec["l2"], "TP differences", spec["changed_tp"])
            assert stats["prefill"]["implementation_pass"] and stats["decode_pass"]
            assert (
                max(tp[k]["max_layer_l2"] for k in ("torch_local", "torch_chain"))
                < 0.01
            )
            if args.tp_codec in ("cols3x4", "cols3x3", "cols3bf"):
                assert spec["changed_tp"] == 0
    save(work / "summary.json", spec)
    return spec


def check_release(entries, args):
    # Only a pinned artifact has a fixed decomposition. Development may fuse,
    # rename or repartition operations without changing the operator contract.
    total = sum(hf.audit.CHUNKS.values())
    for name, expected in {
        "_tp_step": total * (len(args.columns) - 1),
        "_tp_first": total,
        "_tp_end": total,
        "_tp_finish": total,
        "_twin_gate": total,
    }.items():
        count = sum(j["first_warmup"] for j in entries if j["name"] == name)
        if count != expected:
            raise ValueError((name, count, expected))
    for name in ("_transmit", "_receive"):
        assert sum(j["graph_capture"] for j in entries if j["name"] == name) == max(
            hf.audit.CHUNKS.values()
        )


if __name__ == "__main__":
    os.umask(0o077)
    cfg = json.loads(Path(sys.argv[1]).read_bytes())
    cfg["assets"] = Path(cfg["assets"]) if cfg["assets"] else None
    result = execute(argparse.Namespace(**cfg))
    save(Path(sys.argv[2]), result)
