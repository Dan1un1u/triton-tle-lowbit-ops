"""Explicit stages for one BW1000 PV experiment. No scheduler, remote login or board selection."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import reserve
from risk import FRONT
from runner import HERE, REPLAY, ROOT, capture_space, check_cases

STEPS = (
    "verify",
    "aa",
    "build",
    "tail",
    "stress",
    "causal",
    "counters",
    "equivalence",
    "capture",
    "heldout",
    "replay",
    "numeric",
    "fixed",
    "recapture",
    "live",
    "controls",
    "natural",
    "pack",
)
PRESETS = {
    "smoke": ("verify", "build", "tail", "stress", "causal"),
    "complete": STEPS,
    "expanded": STEPS + ("reserve", "challenge"),
    "develop": ("build", "tail", "stress", "causal", "replay", "fixed"),
}


def expand(args):
    phases = []
    for x in args.phases:
        for step in PRESETS.get(x, (x,)):
            phases.append(step)
            if x in ("expanded", "complete") and step == "heldout" and args.variant in FRONT:
                phases.extend(("front", "front-causal"))
    return phases


def plan(args):
    root = args.out.resolve()
    device = args.gpu
    if ROOT in root.parents or ROOT == root:
        raise ValueError("Use a private output directory outside of Git")
    source = (args.captures or (root / "captures")).resolve()
    cases = args.cases and args.cases.resolve()
    if ROOT in source.parents or ROOT == source:
        raise ValueError("Keep captured activations outside of Git")
    phases = expand(args)
    first = args.variant in FRONT
    if not first and set(phases) & {"front", "front-causal"}:
        raise ValueError("A first-chunk policy is required")
    if first and "fixed" in phases and args.rounds < 4:
        raise ValueError("Need four first-chunk pairs")
    if len(phases) != len(set(phases)):
        raise ValueError("A stage appears twice")
    if not cases and {
        "controls",
        "heldout",
        "natural",
        "recapture",
        "reserve",
        "confirmation-capture",
        "front",
    } & set(phases):
        raise ValueError("Use --cases with the six pinned shards, including heldout.json for heldout")
    if set(phases) - {"pack", "verify"} and not device:
        raise ValueError("Select an idle /dev/dri/renderD* via --gpu")
    if not (args.family > 0 and 130 <= args.variant < 9000 and args.rounds >= 2):
        raise ValueError("Invalid family, candidate or repetition count")
    py = [sys.executable, "-B"]
    binary = ["--compiled", root / "build"]
    ids = ["--variants", args.variant]
    verify = ["op", "--verify", *ids]
    types = ["--dtypes", "fp16", "bf16"]
    all_keys = ["--all-chunks"] if first else []
    keys = ["--keys", *([8192] if first else []), 16384, 24576, 32768]

    def prefix(dataset):
        return ["--first-inputs", source / "front" / dataset] if first else []

    model = ["--variant", args.variant, *keys]
    proof = ["--verified", root / "replay"]
    outputs = []
    calls = []

    def cmd(*xs):
        calls.append(list(map(str, xs)))

    def new(x):
        outputs.append(root / x)
        return root / x

    def file(name, *xs):
        cmd(*py, HERE / (name + ".py"), *xs)

    if args.op_source and "confirmation" not in phases:
        raise ValueError("--op-source is only for replaying an independently compiled confirmation")

    def launch(label, *xs):
        if args.op_source and label.startswith("confirmation-") and label != "confirmation-capture":
            runner = (args.op_source / "research/bw1000_pv/runner.py").resolve(strict=True)
            if runner.parent.name != "bw1000_pv":
                raise ValueError("Use the exact clean production worktree")
            cmd(*py, runner, "--gpu", device, "--out", new(label), *xs)
            return
        file("runner", "--gpu", device, "--out", new(label), *xs)

    for step in phases:
        if step == "verify":
            cmd("bash", REPLAY, "verify")
        elif step == "aa":
            for ver in ("a", "aa"):
                op = new("op-" + ver)
                env = ["env", "BW1000_ATTENTION_BUILD=1"] if ver == "aa" else []
                cmd(*env, "bash", REPLAY, "operators", op, device, "attention")
                from_op = ["env", "BW1000_ATTENTION_FROM=" + str(op)] if ver == "aa" else []
                for kind, short in (("pair", "pair"), ("profile", "prof")):
                    cmd(*from_op, "bash", REPLAY, kind, new(short + "-" + ver), device)
            file("handoff_check", root, new("aa.json"))
        elif step == "build":
            launch("build", "compile", f"-DPV_FAMILY={args.family}")
            cmd(
                *py,
                "-c",
                "import isa,json,sys,pathlib; pathlib.Path(sys.argv[2]).write_text(json.dumps(isa.details(sys.argv[1]),indent=2)+'\\n')",
                root / "build/pv_wave.s",
                new("isa.json"),
            )
        elif step == "tail":
            launch(step, *binary, *verify, *types, "--rounds", 21, "--extras")
        elif step == "stress":
            launch(step, *binary, "stress", "--variant", args.variant)
        elif step == "causal":
            if args.variant < 827:
                raise ValueError("Legacy experimental kernels cannot certify strict causality")
            launch(step, *binary, "causal", *ids)
        elif step == "counters":
            launch(step, *binary, "pmc", *ids)
            file("events", root / step / "counters.json", new("events.json"))
        elif step == "equivalence":
            comparison = [930] if (args.family, args.variant) == (65, 928) else []
            launch(step, *binary, "equivalence", *ids, *comparison, "--inputs", 10, "--burst", 4)
        elif step == "front":
            outputs.append(source / "front")
            launch(
                step,
                "--inputs",
                cases,
                "--capture-to",
                source / "front",
                "capture",
                "--combined",
                "--front",
            )
        elif step == "front-causal":
            launch(step, *binary, "--inputs", source / "front" / "base", "causal", "--front", *ids)
        elif step in ("reserve", "confirmation-capture"):
            extra = step == "confirmation-capture"
            samples = source / ("confirmation" if extra else "reserve")
            outputs.append(samples)
            launch(
                step,
                "--inputs",
                cases,
                "--capture-to",
                samples,
                "capture",
                "--reserve",
                *(["--confirmation"] if extra else []),
                *all_keys,
            )
        elif step in ("challenge", "confirmation"):
            extra = step == "confirmation"
            samples = source / ("confirmation" if extra else "reserve")
            for probe in reserve.CONFIRM_NAMES if extra else reserve.NAMES:
                launch(
                    step + "-" + probe,
                    *binary,
                    "--inputs",
                    samples / probe,
                    *verify,
                    *keys,
                    "--layers",
                    *reserve.LAYERS,
                    *(["--all-first-layers"] if first else []),
                    "--dtypes",
                    "bf16",
                    "--no-timing",
                )
            file(
                "challenge",
                samples,
                new(step + ".json"),
                "--variant",
                args.variant,
                *all_keys,
                *(["--prefix", "confirmation-", "--confirmation"] if extra else []),
            )
        elif step == "capture":
            outputs.append(source / "base")
            launch(step, "--capture-to", source / "base", "capture")
        elif step == "heldout":
            outputs.append(source / "heldout")
            launch(step, "--inputs", cases, "--capture-to", source / "heldout", "capture", "--heldout")
        elif step == "replay":
            launch(
                step,
                *binary,
                "--inputs",
                source / "base",
                *prefix("base"),
                *verify,
                *keys,
                *types,
                "--rounds",
                13,
                "--extras",
            )
        elif step == "recapture":
            outputs.append(source / "live")
            launch(
                step,
                *proof,
                "--inputs",
                cases,
                "--capture-to",
                source / "live",
                "capturepv",
                "--combined",
                *all_keys,
                "--variant",
                args.variant,
            )
        elif step in ("numeric", "live"):
            opts = []
            for dataset in ("base", "squad96", "lookup277"):
                path = source / "base" if dataset == "base" else source / "heldout" / dataset
                if step == "live":
                    path = source / "live" / dataset
                name = step + "-check-" + dataset
                launch(
                    name,
                    *binary,
                    "--inputs",
                    path,
                    *(prefix(dataset) if step == "numeric" else []),
                    *verify,
                    *keys,
                    "--layers",
                    *range(48),
                    "--dtypes",
                    "bf16",
                    "--no-timing",
                )
                opts.extend(["--" + dataset, root / name / "op.json"])
            file("numerics", new(step + ".json"), *opts, *all_keys)
            if step == "live":
                file(
                    "capture_proof",
                    new("capture-proof.json"),
                    source / "base",
                    source / "heldout",
                    source / "live",
                    root / "recapture",
                    *(root / ("live-check-" + k) for k in ("base", "squad96", "lookup277")),
                    *(["--first-folder", source / "front"] if first else []),
                )
        elif step == "fixed":
            launch(
                step,
                *proof,
                "model",
                *model,
                "--rounds",
                args.rounds,
                "--profile",
                *(["--first-pair"] if first else []),
            )
            file("fixed", root / step / "paired.json", new("fixed.json"))
            file("receipt", root / "build", root / "replay", root / step, new("fixed-receipt.json"))
            file("profile_pair", root / step, new("profile.json"))
        elif step == "controls":
            for arm in ("bf16", "native", "frozen"):
                launch(arm, "--inputs", cases, arm, "--natural")
        elif step == "natural":
            launch("pv", *proof, "--inputs", cases, "stage", *model)
            file("receipt", root / "build", root / "replay", root / "pv", new("natural-receipt.json"))
        elif step == "pack":
            file(
                "stage",
                "pair",
                new("pairs.json"),
                *(root / x / "requests.json" for x in ("bf16", "native", "frozen", "pv")),
            )
        else:
            raise ValueError(step)
    return calls, outputs


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phases",
        nargs="+",
        choices=STEPS
        + ("reserve", "challenge", "confirmation-capture", "confirmation", "front", "front-causal")
        + tuple(PRESETS),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", help="Use the same idle render node for all arms of one comparison")
    p.add_argument(
        "--captures", type=Path, help="Private scratch directory with base/ and heldout/ subfolders"
    )
    p.add_argument(
        "--cases", type=Path, help="Private folder produced by cases.py and extracted on the same host"
    )
    p.add_argument(
        "--op-source", type=Path, help="Use a pinned production checkout for confirmation op replays"
    )
    p.add_argument("--family", type=int, default=80)
    p.add_argument("--variant", type=int, default=1099)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument(
        "--plan",
        action="store_true",
        help="Print the actions without creating files, running or allocating devices",
    )
    return p


def main():
    args = cli().parse_args()
    calls, outputs = plan(args)
    if args.plan:
        for task in calls:
            print(shlex.join(task))
        return
    if not __debug__:
        raise RuntimeError("Run without -O")
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    # Fail before any expensive model initialization when a combined
    # evaluation would be missing the two non-scoring prompts or space.
    phases = set(expand(args))
    first = int(args.variant in FRONT)
    n = sum(
        weight
        for tag, weight in (
            ("capture", 1),
            ("heldout", 2),
            ("recapture", 3 + first),
            ("reserve", 1 + 2 * first),
            ("confirmation-capture", 1 + 2 * first),
            ("front", 1),
        )
        if tag in phases
    )
    if n:
        capture_space((args.captures or args.out / "captures") / "placeholder", n)
    if "confirmation-capture" in phases:
        check_cases(args.cases, True, False)
        reserve.check(json.loads((args.cases / "confirmation.json").read_bytes()), True)
    if "reserve" in phases:
        check_cases(args.cases, True, False)
        reserve.check(json.loads((args.cases / "reserve.json").read_bytes()))
    if phases & {"front", "heldout", "recapture", "controls", "natural"}:
        check_cases(
            args.cases,
            bool(phases & {"front", "heldout", "recapture"}),
            bool(phases & {"controls", "natural"}),
        )
    env = dict(os.environ)
    for var in ("BW1000_ATTENTION_BUILD", "BW1000_ATTENTION_FROM", "PYTHONOPTIMIZE"):
        env.pop(var, None)
    os.umask(0o077)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    for task in calls:
        print(shlex.join(task), flush=True)
        subprocess.run(task, cwd=HERE, env=env, check=True)


if __name__ == "__main__":
    main()
