"""Run frozen controls plus a locked candidate on separate examples or a full repeat."""

import argparse
import copy
import qa_extra
import squad_complement as extra
import tp_modes
from sensor import telemetry
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import struct
import subprocess
import sys

from run import BASE, HERE, BASELINE, change, check, hf, overlay, site, save, digest


def create(source, shard, dst, retrieval=False):
    if retrieval:
        # Separate ID range from the 384 and the 64 mixed holdout. Six
        # balanced batches of 16 English rows, 16 Chinese and 16 XML requests.
        start = 408 + 48 * shard
        assert 0 <= shard < 6 and start + 48 <= 696
        rows = [["lookup", i, None] for i in range(start, start + 48)]
        assert Counter(i % 3 for _, i, _ in rows) == {0: 16, 1: 16, 2: 16}
        random.Random(811733 + shard).shuffle(rows)
        change(dst / "stage_lookup.py", "0 <= i < 376", "0 <= i < 696")
        (dst / "stage_inputs.json").write_text(json.dumps(rows))
        return digest(dst / "stage_inputs.json")
    from stage_eval import MANIFEST, TOKENIZER

    folder = source / "fresh1/inputs"
    assert digest(folder / "manifest.json") == MANIFEST
    manifest = json.loads((folder / "manifest.json").read_bytes())
    assert manifest["tokenizer_sha256"] == TOKENIZER
    squad = []
    for batch in manifest["batches"][:2]:
        path = folder / batch["file"]
        assert digest(path) == batch["sha256"]
        squad += json.loads(path.read_bytes())
    assert len(squad) == 128 and shard in (0, 1)
    offset = 96 + 16 * shard
    pool = []
    for item in squad[offset : offset + 16]:
        assert item["domain"] == "squad" and item["tokens"] >= 32768 and item["answer"]
        assert (
            hashlib.sha256(struct.pack("<32768I", *item["input"])).hexdigest()
            == item["request_sha256"]
        )
        pool.append(["squad", item["input"], item["answer"]])
    pool.extend(["lookup", i, None] for i in range(376 + 16 * shard, 392 + 16 * shard))
    random.Random(56421 + shard).shuffle(pool)
    assert len(pool) == 32
    change(dst / "stage_lookup.py", "0 <= i < 376", "0 <= i < 408")
    (dst / "stage_inputs.json").write_text(json.dumps(pool))
    return digest(dst / "stage_inputs.json")


def approved_hashes():
    return {
        r["values"]["block"]["input_hash"]
        for r in json.loads((HERE.parent / "pv_quant/stage_pairs.json").read_bytes())
    }


def main():
    if not __debug__:
        raise ValueError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--board", type=int)
    p.add_argument(
        "--sensors",
        type=int,
        default=0,
        help="optional interval in seconds (at least four)",
    )
    p.add_argument("--shard", type=int, choices=range(6), required=True)
    p.add_argument("--assets", type=Path)
    p.add_argument("--variant", default="dual_plan")
    p.add_argument(
        "--replicate", action="store_true", help="repeat the 384 inputs, NOT holdout"
    )
    p.add_argument(
        "--retrieval",
        action="store_true",
        help="fresh 288 retrieval-only cohort, not the 64 mixed holdout",
    )
    p.add_argument(
        "--qa-dir",
        type=Path,
        help="Directory with pinned 704 unused HotpotQA / SQuAD assets",
    )
    p.add_argument(
        "--extra-squad",
        type=Path,
        help="Pinned 692 additional questions, outside the 1,440-prompt T150 evaluation",
    )
    p.add_argument("--act", default="frozen", choices=("exact", "table", "frozen"))
    p.add_argument("--window", action="store_true")
    p.add_argument(
        "--gate-silu", choices=("frozen", "boundary", "accurate"), default="frozen"
    )
    p.add_argument("--tp-codec", default="none", choices=tp_modes.OPTIONS)
    p.add_argument("--decode-packet", action="store_true")
    p.add_argument("--decode", default="down")
    p.add_argument("--split-router", action="store_true")
    p.add_argument("--topk", default="both")
    p.add_argument(
        "--tag", required=True, help="candidate label used in the statistics"
    )
    p.add_argument(
        "--arms",
        choices=(
            "all",
            "controls",
            "candidate",
            "separate",
            "separate_native",
            "native",
            "native_candidate",
        ),
        default="all",
    )
    args = p.parse_args()
    assert args.tag.isidentifier() and args.tag not in ("bf16", "native", "block")
    args.paired = args.profile = args.capture = False
    args.only = "model"
    if (
        sum((args.replicate, args.retrieval, bool(args.qa_dir), bool(args.extra_squad)))
        > 1
    ):
        p.error("select exactly one test cohort")
    args.samples = 64 if args.replicate else (48 if args.retrieval else 32)
    if args.qa_dir:
        args.samples = sum(qa_extra.counts(args.shard).values())
    if args.extra_squad:
        args.samples = extra.count(args.shard)
    assert (
        args.replicate
        or args.retrieval
        or args.qa_dir
        or args.extra_squad
        or args.shard in (0, 1)
    )
    if args.window and (not args.split_router or args.topk not in ("both", "decode")):
        p.error("window requires the split decode router")
    if args.tp_codec != "none" and args.variant not in ("dual_plan", "dual_square"):
        p.error("the optional codec is specific to dual_plan")
    root, runtime, devices, env = site(args)
    board = int(devices.split(",")[0]) // 2
    order = ["bf16", "native", "block", "candidate"]
    if args.arms == "controls":
        order.pop()
    if args.arms == "candidate":
        order = ["candidate"]
    if args.arms == "native":
        order = ["native"]
    if args.arms == "native_candidate":
        order = ["native", "candidate"]
    diagnostic = args.arms in ("separate", "separate_native")
    if diagnostic:
        order = ["native"] if args.arms == "separate_native" else ["bf16", "native"]
    if args.replicate or args.retrieval or args.qa_dir or args.extra_squad:
        # Balanced opposite pairs ensure both directions of each comparison.
        # Use a deterministic order to avoid choosing arms based on current speed.
        if args.shard % 2:
            order.reverse()
        shift = (args.shard // 2) % len(order)
        if args.shard % 2:
            shift = (-shift) % len(order)
        order = order[shift:] + order[:shift]
    elif args.shard:
        order.reverse()
    work = root / "reports" / ("mlphold-" + secrets.token_hex(6))
    work.mkdir(mode=0o700)
    print("RUN_DIR", work, "DIES", devices, flush=True)
    manifest = dict(
        variant=args.variant,
        decode=args.decode,
        topk=args.topk,
        split_router=args.split_router,
        label=args.tag,
        sensors=args.sensors,
        heldout=not args.replicate,
        retrieval=args.retrieval,
        qa704=bool(args.qa_dir),
        base=BASELINE,
        snapshot=hf.PIN,
        devices=devices,
        shard=args.shard,
        samples=args.samples,
        gate_silu=args.gate_silu,
        act=args.act,
        window=args.window,
        tp_codec=args.tp_codec,
        decode_packet=args.decode_packet,
        head=os.getenv("T150_DEVELOPMENT_SHA")
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE, text=True
        ).strip(),
        order=order,
    )
    if args.extra_squad:
        manifest["extra_squad"] = extra.INDEX
    if diagnostic:
        manifest["separate_prefill_rope"] = {}
    save(work / "manifest.json", manifest)
    forbidden = approved_hashes()
    assert len(forbidden) == 384
    rows = {}
    for arm in order:
        custom = arm == "candidate"
        name = "block-dev" if custom else arm
        job = work / f"{work.name}-{args.shard}-{name}"
        job.mkdir()
        opts = env.copy()
        build_options = copy.copy(args)
        if args.qa_dir or args.extra_squad:
            # The frozen exporter can install <=64 input placeholders. Replace them before dispatch.
            build_options.samples = 64
        tree, meta = hf.build(job, "block" if custom else arm, opts, build_options)
        inputs = (
            extra.install(args.extra_squad, args.shard, tree / "qwen3_int8")
            if args.extra_squad
            else qa_extra.install(args.qa_dir, args.shard, tree / "qwen3_int8")
            if args.qa_dir
            else (
                digest(tree / "qwen3_int8/stage_inputs.json")
                if args.replicate
                else create(
                    args.assets, args.shard, tree / "qwen3_int8", args.retrieval
                )
            )
        )
        assert manifest.setdefault("input_sha256", inputs) == inputs
        if diagnostic:
            from instrument_control import separate

            assert arm in ("bf16", "native")
            manifest["separate_prefill_rope"][arm] = separate(tree)
        if custom:
            info = overlay(tree, args, job)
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
        with telemetry(job, devices, args.sensors):
            data = hf.model(tree, opts, args, job, arm, meta, [])
        if diagnostic:
            from instrument_control import check_separate

            check_separate(work.parent / job.name, len(data))
        if custom:
            check(job, info, args.samples)
        assert len({r["input_hash"] for r in data}) == args.samples
        assert all((r["input_hash"] in forbidden) == args.replicate for r in data)
        expected = dict(lookup=48) if args.retrieval else dict(squad=16, lookup=16)
        if args.replicate:
            expected.update(hotpot=32)
        if args.qa_dir:
            expected = qa_extra.counts(args.shard)
            qa_extra.check(data, args.shard, inputs)
        if args.extra_squad:
            expected = {"squad": extra.count(args.shard)}
            extra.check(
                data, args.shard, inputs, extra.index(args.extra_squad / "index.json")
            )
        assert Counter(r["domain"] for r in data) == expected
        rows[args.tag if custom else arm] = data
        assert all(
            len({v["input_hash"] for v in group}) == 1 for group in zip(*rows.values())
        )
        save(work / "manifest.json", manifest)
        save(work / "rows.json", rows)
        print("FINISHED", arm, len(data), flush=True)


if __name__ == "__main__":
    main()
