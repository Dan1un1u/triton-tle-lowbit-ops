"""Start one isolated experiment using the locked BW1000 handoff container."""

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPLAY = ROOT / "backends/hygon_bw1000/tools/replay.sh"
SHELL_HASH = "2c6d94cef8be461177563a1f0d0c50910ad842a4f7c85f0a6c8ba88f5b9a0c79"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_cases(where, need_heldout, need_stage):
    # Pinned T150 archive. The scoring scripts are executable, so do not
    # trust a mutable manifest next to the scripts without verifying it.
    meta = json.loads((where / "source.json").read_bytes())
    payload = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    if (
        hashlib.sha256(payload).hexdigest()
        != "a8dc54f0486fc1310fc3d98ece7e7b8035a7ec6c0c2c88db956e9aa3b2b5fbd4"
    ):
        raise ValueError("Wrong T150 manifest. See cases.py and HANDOFF.md")
    for name, digest in meta["files"].items():
        if need_stage or name == "stage_lookup.py":
            if (where / name).is_symlink() or sha(where / name) != digest:
                raise ValueError(f"Changed T150 file {name}")
    if need_heldout:
        extra = where / "heldout.json"
        if (
            not extra.is_file()
            or sha(extra) != "22e9ea02b22fb3e9dd9d3611cef258e2c52a42c3d4e5734fdb5128c156e2c374"
        ):
            raise ValueError("Diagnostic inputs missing or changed. Prepare with cases.py --heldout")


def snapshot_blocks(args):
    # A live layer writes four ~105 MiB slabs. Round up to 12 GiB units.
    # Keep argument parsing local so the selected source checkout cannot
    # be shadowed by an option string while hashing the launch files.
    if "--snapshot-cohort" not in args:
        return 2
    selection=args[args.index("--snapshot-layers")+1]
    layers=list(range(48)) if selection=="all" else list(map(int,selection.split(",")))
    selected=list(map(int,args[args.index("--snapshot-cohort")+1].split(",")))
    assert layers==sorted(set(layers)) and 0<=min(layers)<=max(layers)<48
    assert selected==sorted(set(selected)) and 0<=min(selected)<=max(selected)<64
    return (len(layers)*len(selected)+23)//24


def capture_space(destination, count):
    # Q for chunks 2..4 and KV for chunks 1..4, all BF16. 12 GiB
    # per 32K request, plus file headers and filesystem allocation.
    per_case = 48 * 8192 * 128 * (3 * 32 + 4 * 8) * 2
    required = count * (per_case + 16 * 1024**2)
    path = destination.resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("Use a private directory outside the worktree for activations")
    parent = next(p for p in path.parents if p.is_dir())
    available = shutil.disk_usage(parent).free
    if required > available:
        raise OSError(f"{path} requires {required} bytes but the filesystem has {available} bytes free")
    return required


def stage_peer(peer, tested, current, source):
    """Accept only a verified production 1017 library. Never load the peer in timed jobs."""
    import receipt
    from reproduce import recipe

    pin = recipe("b74g")
    peer = peer.resolve(strict=True)
    checks = receipt.op_check(peer, pin["variant"], 256)
    live = receipt.op_check(tested, current["variant"], 256)
    assert live["binary"] == current["binary"] != pin["binary"]
    assert all(
        ("bf16", n, 47, 256) in arm["cases"] for arm in (checks, live) for n in (8192, 16384, 24576, 32768)
    )
    saved = receipt.read(HERE / "evidence/b74g-receipt.json")
    assert checks["binary"] == pin["binary"] == saved["proof"]["binary"]
    assert checks["stage"] == saved["proof"]["stage"]
    a, b = receipt.origin(peer), receipt.origin(tested)
    assert a["scaffold"] == pin["source"] and b["scaffold"] == current["source"]
    assert a["image"] == b["image"] == saved["image"] and a["pci"] == b["pci"]
    for k, h in saved["op_source"].items():
        assert a["source"][k] == h
    assert b["source"]["pv_stage.py"] == sha(source / "pv_stage.py")
    assert b["source"]["pv_wave.hip"] == sha(source / "pv_wave.hip")
    text = ""
    for src, name in (("pv_stage.py", "peer_stage.py"), ("pv_wave.so", "peer_1017.so")):
        text += "cp " + shlex.quote(str(peer / src)) + ' "$out/' + name + '"\n'
    return text, dict(source=pin["source"], proof=checks, primary=live, pci=a["pci"], image=a["image"])


def launch(*, HERE=HERE, study=None):
    """Optional research overlay. The default path and all proof checks stay intact."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=Path, required=True, help="An idle /dev/dri/renderD* node")
    p.add_argument("--out", type=Path, required=True, help="New directory for this run")
    p.add_argument("--compiled", type=Path, help="Directory from compile action")
    p.add_argument("--panel", type=Path, help="Include the separately sealed post-selection case set")
    p.add_argument("--tail-op",type=Path,help="Verified same-board joint SwiGLU and Down replay")
    p.add_argument("--mv-op",type=Path,help="Captured real GEMV inputs and operator correctness on this board")
    p.add_argument("--mv-proof",type=Path,help="Projection shadow checks on the same board and live binary")
    p.add_argument("--route-proof", type=Path, help="Same-board real routed IDs, weights, and captured graph")
    p.add_argument("--page-op", type=Path, help="Two-page Decode graph operator verification")
    p.add_argument("--page-proof", type=Path, help="Every generated query compared to mode 5 on this card")
    p.add_argument("--moe-proof", type=Path, help="Same-board verification of complete MoE chain")
    p.add_argument("--inputs", type=Path, help="Read-only local inputs")
    p.add_argument(
        "--first-inputs", type=Path, help="Matching frozen first-chunk capture for 4-chunk replay"
    )
    p.add_argument("--capture-to", type=Path, help="New private directory for device-local captures")
    p.add_argument("--verified", type=Path, help="Single-op verification directory")
    p.add_argument(
        "--grid-variant",
        type=int,
        choices=(1099, *range(1111, 1125)),
        default=1099,
        help="Explicit variant for a full, untimed live PyTorch grid only",
    )
    p.add_argument(
        "--triad-variant",
        type=int,
        choices=(1099, *range(1117, 1126)),
        default=1099,
        help="Interleave a verified pair with frozen (1125 compares against 1119)",
    )
    p.add_argument(
        "--screen-family", choices=(81, 82), type=int, help="Guard sweep design for thresholds only"
    )
    p.add_argument("--probe-source", type=Path, help="Pinned clean checkout for diagnostic instrumentation")
    p.add_argument(
        "--peer-verified", type=Path, help="Verified 1017 op directory for the untimed dual check"
    )
    p.add_argument(
        "action",
        choices=(
            "micro",
            "moe",
            "expert-pmc",
            "producer",
            "key-range",
            "expert-tail",
            "tail-build",
            "tail-wave",
            "moe-groups",
            "mix-norm",
            "o-direct",
            "norm-qkv",
            "norm-router",
            "norm-probe",
            "o-rows",
            "page-build",
            "mv-build",
            "gemv",
            "pages",
            "route",
            "delta",
            "design",
            "fit",
            "resident",
            "front-error",
            "clocks",
            "pmc",
            "bounds",
            "livecontrol",
            "expgrid",
            "centergrid",
            "stress",
            "causal",
            "boundtest",
            "occupancy",
            "equivalence",
            "windows",
            "rescue",
            "ablate",
            "copy",
            "compile",
            "survey",
            "split",
            "sharing",
            "breakdown",
            "op",
            "model",
            "capture",
            "capturepv",
            "livecheck",
            "head-replay",
            "bounds",
            "livecontrol",
            "bf16",
            "native",
            "frozen",
            "stage",
            "pressure",
            "sensitive",
            "dual",
            "grid",
            "terms",
            "guard-cross",
            "thresholds",
            "triad",
        ),
    )
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert sha(REPLAY) == SHELL_HASH, "Re-audit launcher changes against b899412"
    out = a.out.resolve()
    if out == ROOT or ROOT in out.parents:
        raise ValueError("Select an output directory outside the repository")
    need_extra = any(m in a.args for m in ("--heldout", "--combined", "--reserve"))
    dual = a.action == "dual"
    triad = a.action == "triad"
    grid = a.action in ("grid", "terms", "thresholds", "guard-cross")
    overlays = {
        "sensitive": ("sensitive.py", "repair_math.py"),
        "grid": ("grid.py", "sensitive.py", "repair_math.py"),
        "terms": ("terms.py", "front_error.py", "sensitive.py", "repair_math.py", "grid.py"),
        "guard-cross": ("guard_cross.py", "front_error.py", "sensitive.py", "repair_math.py", "grid.py"),
        "dual": ("dual.py",),
        "thresholds": ("thresholds.py", "sensitive.py", "repair_math.py"),
        "triad": ("triad.py",),
    }
    probe = a.action in overlays
    if bool(a.peer_verified) != dual or dual and not a.verified:
        p.error("Only dual uses both --verified and --peer-verified")
    if a.grid_variant != 1099 and a.action != "grid":
        p.error("Only a live grid accepts --grid-variant")
    if a.triad_variant != 1099 and not triad:
        p.error("Only triad accepts --triad-variant")
    if a.screen_family is not None and a.action != "thresholds":
        p.error("--screen-family only applies to thresholds")
    source = HERE
    if bool(a.probe_source) != probe:
        p.error(
            "Supply --probe-source only for sensitive, dual, grid, terms, guard-cross, thresholds or triad"
        )
    if probe:
        from reproduce import REL, pinned, recipe

        selected = a.triad_variant if triad else a.grid_variant
        if a.action == "guard-cross":
            record = recipe("b82h")
            assert record["variant"] == 1119
        elif triad and selected == 1125:
            record = json.loads((HERE / "evidence/b83-release.json").read_bytes())
            assert record["variant"] == selected and record["family"] == 83
        elif a.action == "thresholds" or selected != 1099:
            group = a.screen_family or (82 if selected >= 1117 else 81)
            record = json.loads((HERE / f"evidence/b{group}-design.json").read_bytes())
            assert record["family"] == group
            assert selected in record["arms"]
            record["variant"] = selected
        else:
            record = recipe("b74g" if a.action == "sensitive" else "b80h")

        checkout = a.probe_source.resolve(strict=True)
        pinned(checkout, record)
        source = checkout / REL
        if out.is_relative_to(checkout):
            raise ValueError("Keep probe results outside both repositories")
        assert sha(REPLAY) == sha(checkout / REPLAY.relative_to(ROOT))
    need_natural = probe or a.action in ("stage", "pressure") or "--natural" in a.args or "--snapshot-cohort" in a.args
    if need_extra or need_natural:
        if a.inputs is None:
            raise ValueError("Use --inputs with the pinned cases")
        check_cases(a.inputs, need_extra, need_natural)
        if "--reserve" in a.args:
            import reserve

            confirm = "--confirmation" in a.args
            file = "confirmation.json" if confirm else "reserve.json"
            reserve.check(json.loads((a.inputs / file).read_bytes()), confirm)
    if out.exists():
        raise FileExistsError(out)
    if a.action == "pressure":
        import pressure

        if a.verified is None:
            p.error("Use --verified with a four-chunk replay")
        pressure_proof = pressure.evidence(a.verified, HERE)
    script = REPLAY.read_text()
    if a.action in ("compile", "page-build", "mv-build", "tail-build"):
        stem = {"compile":"pv_wave", "page-build":"page_pair", "mv-build":"wave_mv", "tail-build":"down_tail"}[a.action]
        # No devices, card lock or model mounts while preparing the binary.
        out.mkdir(mode=0o700, parents=True)
        image = next(line.split("=", 1)[1] for line in script.splitlines() if line.startswith("image="))
        for name in ("build.sh", stem + ".hip"):
            shutil.copyfile(HERE / name, out / name)
        report = {
            "args": sys.argv[1:],
            "image": image,
            "source": {name: sha(out / name) for name in ("build.sh", stem + ".hip")},
        }
        (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--pull",
                "never",
                "-v",
                str(out) + ":/work",
                "-w",
                "/work",
                "--entrypoint",
                "bash",
                image,
                "build.sh",
                stem + ".hip",
                *a.args,
            ],
            check=True,
        )
        report["binary"] = sha(out / (stem + ".so"))
        (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    # Reuse the handoff preamble verbatim for device, shared lock, idle check,
    # paired render/card, compiler and mounts. Do not touch the handoff script.
    base = script[: script.index('case "$action" in\n    pair)')]
    # 1099's full PyTorch replay costs ~4 min per prompt on this machine.
    # Accept a whole 64-prompt shard, while retaining the ordinary deadline
    # for all other jobs. Small index ranges still recover faster on interruption.
    limit = "390m" if a.action == "grid" else "160m"
    base = base.replace("timeout --kill-after=20s 25m", f"timeout --kill-after=20s {limit}")
    extra = []
    if a.inputs:
        extra += ["-v", str(a.inputs.resolve(strict=True)) + ":/cases:ro"]
    if a.panel:
        import unseen
        assert need_natural and a.action in ("bf16", "native", "frozen", "stage") and a.inputs
        assert not ({"--extra-recall", "--limit", "--reserve", "--shards"} & set(a.args))
        unseen.verify(a.panel)
        extra += ["-v", str(a.panel.resolve(strict=True)) + ":/unseen:ro"]
    if a.first_inputs:
        assert a.action in ("op", "rescue", "delta", "design", "fit", "expert-tail", "tail-wave") and a.inputs
        extra += ["-v", str(a.first_inputs.resolve(strict=True)) + ":/first:ro"]
    if "--snapshot-layers" in a.args:
        assert a.action=="model" and a.capture_to and "--solo" in a.args
        assert not a.panel and not a.capture_to.exists()
        # 192 Q rows, new physical K/V, scales and BF16 results per trajectory.
        capture_space(a.capture_to,snapshot_blocks(a.args))
        a.capture_to.mkdir(mode=0o700, parents=True)
        extra += ["-v", str(a.capture_to.resolve()) + ":/captured"]
    if a.action in ("capture", "capturepv"):
        assert a.capture_to
        number = 3 if "--combined" in a.args else 2 if "--heldout" in a.args else 1
        # A first-only capture keeps QKV from one chunk: 3.75 GiB per prompt.
        # Six reserve prompts with a complete first chunk and eight sampled late layers:
        # 6 * (3.75 + 3 * 0.625) GiB = 33.75 GiB, plus serialization overhead.
        if "--reserve" in a.args and "--all-chunks" in a.args:
            number = 2
        capture_space(a.capture_to, 1 if "--front" in a.args else number + int("--all-chunks" in a.args))
        a.capture_to.mkdir(mode=0o700, parents=True)
        extra += ["-v", str(a.capture_to.resolve()) + ":/captured"]
    base = base.replace("--shm-size=8g", shlex.join(extra) + " --shm-size=8g")
    if probe:
        base += "\ncp " + shlex.quote(str(source)) + '/*.{hip,py,sh} "$out"/\n'
        if dual:
            peer_copy, peer_mark = stage_peer(a.peer_verified, a.verified, record, source)
            base += peer_copy
        elif grid or triad:
            import receipt

            if not a.verified:
                p.error("This probe requires a verified replay at the selected pin")
            info = receipt.origin(a.verified)
            assert info["scaffold"] == record["source"]
            test = receipt.op_check(a.verified, record["variant"], 256)
            assert test["binary"] == record["binary"]
            assert all(("bf16", n, 47, 256) in test["cases"] for n in (8192, 16384, 24576, 32768))
            if a.action == "thresholds":
                assert all(receipt.op_check(a.verified, v, 256) == test for v in record["arms"])
            if triad or a.action == "guard-cross":
                companion = {1099: 1017, 1125: 1119}.get(a.triad_variant, 1099) if triad else 1099
                assert receipt.op_check(a.verified, companion, 256) == test
                assert all(
                    (d, n, 47, 256) in test["cases"]
                    for d in ("fp16", "bf16")
                    for n in (8192, 16384, 24576, 32768)
                )
        for filename in overlays[a.action]:
            base += 'cp "$repo"/research/bw1000_pv/' + filename + ' "$out"/\n'
    else:
        base += '\ncp ' + shlex.quote(str(source)) + '/*.{hip,py,sh} "$out"/\n'
    base += (
        "printf '%s\\n' "
        + shlex.quote(
            json.dumps(
                {
                    "args": sys.argv[1:],
                    **({"pressure": pressure_proof} if a.action == "pressure" else {}),
                    **(
                        dict(
                            probe={n: sha(HERE / n) for n in (*overlays[a.action], "runner.py")},
                            **({"peer": peer_mark} if dual else {}),
                            **(
                                {"tested": dict(pci=info["pci"], image=info["image"], proof=test)}
                                if grid or triad
                                else {}
                            ),
                            **({"grid_variant": a.grid_variant} if a.action == "grid" else {}),
                            **({"triad_variant": a.triad_variant} if triad else {}),
                            **({"screen_arms": record["arms"]} if a.action == "thresholds" else {}),
                            pinned=record["source"],
                        )
                        if probe
                        else {}
                    ),
                    "source": {
                        p.name: sha(p)
                        for p in sorted(source.iterdir())
                        if p.suffix in (".py", ".hip", ".sh")
                    },
                }
            )
        )
        + ' > "$out/run.json"\n'
    )
    commands = {
        "breakdown": ["breakdown", "custom", "/work/operator_base.py"],
        "sharing": ["sharing", "custom", "/work/sharing.py"],
        "split": ["split", "custom", "/work/split_error.py"],
        "survey": ["survey", "custom", "/work/survey.py"],
        "micro": ["micro", "custom", "/work/micro.py"],
        "moe": ["moe", "custom", "/work/moe_replay.py"],
        "expert-pmc": ["expert-pmc", "custom", "/work/expert_pmc.py"],
        "design": ["design", "custom", "/work/pv_design.py"],
        "fit": ["fit", "custom", "/work/fit_screen.py"],
        "delta": ["delta", "custom", "/work/pv_delta.py"],
        "route": ["route", "custom", "/work/route_replay.py"],
        "producer": ["producer", "custom", "/work/qkv_replay.py"],
        "key-range": ["key-range", "custom", "/work/key_range.py"],
        "tail-wave": ["tail-wave", "custom", "/work/tail_wave.py"],
        "expert-tail": ["expert-tail", "custom", "/work/expert_tail.py"],
        "moe-groups": ["moe-groups", "custom", "/work/moe_groups.py"],
        "mix-norm": ["mix-norm", "custom", "/work/mix_norm.py"],
        "o-direct": ["o-direct", "custom", "/work/o_direct.py"],
        "norm-qkv": ["norm-qkv", "custom", "/work/norm_qkv.py"],
        "norm-router": ["norm-router", "custom", "/work/norm_router.py"],
        "norm-probe": ["norm-probe", "custom", "/work/norm_probe.py"],
        "o-rows": ["o-rows", "custom", "/work/o_replay.py"],
        "pages": ["pages", "custom", "/work/page_replay.py"],
        "gemv": ["gemv", "custom", "/work/mv_replay.py"],
        "resident": ["resident", "custom", "/work/resident.py"],
        "front-error": ["front-error", "custom", "/work/front_error.py"],
        "expgrid": ["expgrid", "custom", "/work/exp_grid.py"],
        "centergrid": ["centergrid", "custom", "/work/center_grid.py"],
        "livecontrol": ["livecontrol", "custom", "/work/live_control.py"],
        "bounds": ["bounds", "custom", "/work/bounds.py"],
        "stress": ["stress", "custom", "/work/stress.py"],
        "occupancy": ["occupancy", "custom", "/work/occupancy.py"],
        "equivalence": ["equivalence", "custom", "/work/equivalence.py"],
        "causal": ["causal", "custom", "/work/causal.py"],
        "boundtest": ["boundtest", "custom", "/work/bound_replay.py"],
        "windows": ["windows", "custom", "/work/windows.py"],
        "rescue": ["rescue", "custom", "/work/rescue_proof.py"],
        "ablate": ["ablate", "custom", "/work/ablate.py"],
        "copy": ["copy", "custom", "/work/copy_check.py"],
        "pmc": ["pmc", "custom", "/work/pmc.py"],
        "clocks": ["clocks", "custom", "/work/clocks.py"],
        "op": ["op", "custom", "/work/pv_op.py"],
        "capture": ["capture", "custom", "/work/pv_capture.py"],
        "capturepv": ["capturepv", "custom", "/work/pv_capture.py"],
        "livecontrol": ["livecontrol", "custom", "/work/live_control.py"],
        "bounds": ["bounds", "custom", "/work/bound_check.py"],
        "livecheck": ["livecheck", "custom", "/work/live_reference.py"],
        "head-replay": ["head-replay", "custom", "/work/head_replay.py"],
        "model": ["model", "custom", "/work/pv_model.py"],
        "stage": ["stage", "custom", "/work/pv_model.py", "--natural"],
        "pressure": ["pressure", "custom", "/work/pressure.py"],
        "sensitive": ["sensitive", "custom", "/work/sensitive.py"],
        "dual": ["dual", "custom", "/work/dual.py"],
        "grid": ["grid", "custom", "/work/grid.py"],
        "terms": ["terms", "custom", "/work/terms.py"],
        "guard-cross": ["guard-cross", "custom", "/work/guard_cross.py"],
        "thresholds": ["thresholds", "custom", "/work/thresholds.py"],
        "triad": ["triad", "custom", "/work/triad.py"],
        "frozen": ["frozen", "custom", "/work/pv_frozen.py"],
        "bf16": ["bf16", "official", "/work/pv_official.py", "--arm", "bf16"],
        "native": ["native", "official", "/work/pv_official.py", "--arm", "native"],
    }
    if a.action in ("micro", "resident"):
        source = a.action + ".hip"
        base += (
            'docker run --rm --pull=never --network none --name "flagos-$label-build" '
            '-v "$out:/work" -w /work --entrypoint bash "$image" build.sh '
            + shlex.join([source, *a.args])
            + "\n"
        )
    elif a.action in (
        "op",
        "clocks",
        "pmc",
        "copy",
        "ablate",
        "stress",
        "causal",
        "boundtest",
        "occupancy",
        "equivalence",
        "windows",
        "rescue",
        "model",
        "stage",
        "pressure",
        "sensitive",
        "dual",
        "grid",
        "terms",
        "guard-cross",
        "thresholds",
        "triad",
        "capturepv",
        "head-replay",
    ):
        tested = (
            a.compiled
            if a.action
            in (
                "op",
                "clocks",
                "pmc",
                "copy",
                "ablate",
                "stress",
                "causal",
                "boundtest",
                "occupancy",
                "equivalence",
                "windows",
                "rescue",
            )
            else a.verified
        )
        if tested is None:
            raise ValueError("Need --compiled for op or --verified for model and stage")
        run = json.loads((tested / "run.json").read_text())
        assert run["source"]["pv_wave.hip"] == sha(source / "pv_wave.hip")
        lib = tested.resolve() / "pv_wave.so"
        if a.action in (
            "op",
            "clocks",
            "pmc",
            "copy",
            "ablate",
            "stress",
            "causal",
            "boundtest",
            "occupancy",
            "equivalence",
            "windows",
            "rescue",
        ):
            assert sha(lib) == run["binary"]
        else:
            proof = json.loads((tested / "op.json").read_text())
            assert proof["binary"] == sha(lib) and proof["verified"]
            assert proof["stage"] == sha(source / "pv_stage.py")
            assert run["source"]["risk.py"] == sha(source / "risk.py")
            if probe:
                assert proof["binary"] == record["binary"]
                assert all(
                    run["source"][n] == sha(source / n)
                    for n in ("pv_common.py", "pv_worker.py", "pv_ref.py")
                )
            base += "cp " + shlex.quote(str(tested.resolve() / "op.json")) + ' "$out/proof.json"\n'
        base += "cp " + shlex.quote(str(lib)) + ' "$out/pv_wave.so"\n'
    if a.action == "tail-wave":
        if not a.compiled or not a.inputs or not a.first_inputs:
            p.error("Need a compiled tail-build, Decode and MoE fixtures")
        lib=a.compiled.resolve(strict=True)/"down_tail.so"
        record=json.loads((lib.parent/"run.json").read_bytes())
        assert sha(lib)==record["binary"] and record["source"]["down_tail.hip"]==sha(HERE/"down_tail.hip")
        base += "cp " + shlex.quote(str(lib)) + ' "$out/down_tail.so"\n'
    if a.action == "gemv":
        if not a.compiled or not a.inputs:
            p.error("Use --compiled with mv-build and --inputs with a real Decode GEMV fixture")
        lib = a.compiled.resolve(strict=True) / "wave_mv.so"
        recorded = json.loads((lib.parent / "run.json").read_bytes())
        assert sha(lib) == recorded["binary"]
        assert recorded["source"]["wave_mv.hip"] == sha(HERE / "wave_mv.hip")
        base += "cp " + shlex.quote(str(lib)) + ' "$out/wave_mv.so"\n'
    if a.action == "pages":
        if not a.compiled or not a.inputs:
            p.error("Use --compiled with the page-build and --inputs with a projected 32K case")
        lib = a.compiled.resolve(strict=True) / "page_pair.so"
        recorded = json.loads((lib.parent / "run.json").read_bytes())
        assert sha(lib) == recorded["binary"]
        assert recorded["source"]["page_pair.hip"] == sha(HERE / "page_pair.hip")
        base += "cp " + shlex.quote(str(lib)) + ' "$out/page_pair.so"\n'
    if a.page_op or a.page_proof:
        assert a.action in ("model","stage") and a.verified and a.page_op and a.route_proof
        folder = a.page_op.resolve(strict=True)
        meta = json.loads((folder / "run.json").read_bytes())
        page = json.loads((folder / "page.json").read_bytes())
        assert "--decode-pages" in a.args
        plan = a.args[a.args.index("--decode-pages")+1]
        lib = folder / "page_pair.so"
        assert page["complete"] and page["binary"] == sha(lib)
        assert all(meta["source"][f] == sha(HERE / f) for f in ("page_pair.hip","page_device.py","page_replay.py"))
        check = page["tests"][plan]
        assert max(check["same_l2"] + check["change_l2"]) < .01
        assert check["mode"] >= 0 and page["full"]["graph_replay_verified"]
        assert (folder / "device.txt").read_text() == (a.verified / "device.txt").read_text()
        base += "cp " + shlex.quote(str(lib)) + ' "$out/page_pair.so"\n'
        base += "cp " + shlex.quote(str(folder/"page.json")) + ' "$out/page-op.json"\n'
        if a.page_proof:
            assert "--page-shadow" not in a.args
            trace = a.page_proof.resolve(strict=True)
            live = json.loads((trace / "run.json").read_bytes())
            result = json.loads((trace / "page-audit.json").read_bytes())
            assert result["verified"] and result["rows"] == 6096 and result["choice"] == plan
            assert result["library"] == sha(lib) and result["bus"] == page["bus"]
            assert result["attention"] == proof["binary"]
            assert live["source"]["page_live.py"] == sha(HERE / "page_live.py")
            assert (trace / "device.txt").read_text() == (a.verified / "device.txt").read_text()
            base += "cp " + shlex.quote(str(trace / "page-audit.json")) + ' "$out/page-checked.json"\n'
        else:
            assert "--page-shadow" in a.args and a.action == "model"
    if a.tail_op or "--wave-tail" in a.args:
        assert a.tail_op and "--wave-tail" in a.args and a.mv_op and a.verified and a.action in ("model","stage")
        folder=a.tail_op.resolve(strict=True)
        tail=json.loads((folder/"wave-tail.json").read_bytes())
        link=folder/"down_tail.so"
        assert tail["complete"] and tail["library"]==sha(link)
        assert tail["tree"]==2 and tail["probe"]["changed"][2]==0 and tail["probe"]["rounds"]==128
        assert tail["timing"]["graph_replay_verified"] and tail["layers"]==[0,12,24,47]
        from bridge_check import TAIL_MODE
        assert len(tail["tests"][str(TAIL_MODE)])==4
        for record in tail["tests"][str(TAIL_MODE)]:
            assert record["changed"]==[0,0,0] and record["timed"]==0
            assert max(record["l2"]+[record["timed_l2"]])<.01
        stress=tail["math_stress"][str(TAIL_MODE)]
        assert stress["mode"]==TAIL_MODE and stress["rows"]==8192
        assert stress["changed"]==[0]*4 and stress["worst_l2"]==[0.]*3
        assert tail["activation"]["elements"]==4391168
        assert tail["activation"]["results"][str(TAIL_MODE-24)]["count"]==0
        assert (folder/"device.txt").read_text()==(a.verified/"device.txt").read_text()
        account=json.loads((folder/"run.json").read_bytes())
        assert all(account["source"][k]==sha(HERE/k) for k in
                   ("down_tail.hip","tail_wave.py","tail_grid.py","expert_tail.py"))
        base+="cp "+shlex.quote(str(link))+' "$out/down_tail.so"\n'
        base+="cp "+shlex.quote(str(folder/"wave-tail.json"))+' "$out/tail-proof.json"\n'
    if a.mv_op or a.mv_proof or "--mv-gate" in a.args or "--mv-o" in a.args:
        assert a.mv_op and a.verified and a.route_proof and a.action in ("model","stage")
        src=a.mv_op.resolve(strict=True)
        code=src/"wave_mv.so"
        op=json.loads((src/"mv.json").read_bytes())
        meta=json.loads((src/"run.json").read_bytes())
        assert op["complete"] and op["library"]==sha(code)
        assert all(meta["source"][k]==sha(HERE/k) for k in ("wave_mv.hip","mv_device.py","mv_replay.py"))
        assert (src/"device.txt").read_text()==(a.verified/"device.txt").read_text()
        modes={t:int(a.args[a.args.index("--mv-"+t)+1]) for t in ("gate","o") if "--mv-"+t in a.args}
        assert modes and op["source"]["replays"]==127
        from panel_contract import RANK_MODES
        ranked=modes.get("gate") in RANK_MODES
        if ranked:
            assert op["rank"]["actual_logits"]
            observed=op["rank"]["modes"][str(modes["gate"])]
            assert observed["experts_exact"] and observed["worst_l2"]<1e-5
            assert all(meta["source"][k]==sha(HERE/k) for k in ("rank_gate_replay.py","route_device.py"))
        for name,mode in modes.items():
            t=op["tests"][name if name=="gate" else "o_full"]
            assert t["timing"]["graph_replay_verified"]
            assert not any(t["check"][str(mode)]["changed"])
            assert 0<=max(t["check"][str(mode)]["l2"])<.01
            if name=="o" and mode>=20:
                assert op["rounding"]["changed"]==0
            if mode>=40:
                assert name=="gate" and str(mode) in op["gate_layouts"]
                assert all(meta["source"][k]==sha(HERE/k) for k in ("gate_panel.py","panel_contract.py"))
        base+="cp "+shlex.quote(str(code))+' "$out/wave_mv.so"\n'
        base+="cp "+shlex.quote(str(src/"mv.json"))+' "$out/mv-op.json"\n'
        if a.mv_proof:
            assert "--mv-shadow" not in a.args
            folder=a.mv_proof.resolve(strict=True)
            po=json.loads((folder/"mv-audit.json").read_bytes())
            mb=json.loads((folder/"run.json").read_bytes())
            assert po["shadow"] and po["verified"] and po["replays"]==127 and po["steps"]==6096
            assert modes.items()<=po["modes"].items() and po["library"]==sha(code)
            assert po["bus"]==op["bus"] and po["attention"]==proof["binary"]
            assert (folder/"device.txt").read_text()==(a.verified/"device.txt").read_text()
            assert all(mb["source"][k]==sha(HERE/k) for k in ("mv_live.py","mv_device.py"))
            assert ("--o-direct" in a.args)==("direct_mode" in po.get("out_rows",{}))
            if "--o-direct" in a.args:
                from o_contract import check_shadow
                check_shadow(po["out_rows"])
                assert all(mb["source"][k]==sha(HERE/k) for k in
                           ("decode_bridge.py","o_live.py","o_contract.py","o_direct.py",
                            "o_rows.py","qkv_device.py","pv_model.py"))
            if "--wave-tail" in a.args:
                chosen=po["wave_tail"]
                assert chosen["verified"] and chosen["shadow"] and chosen["changes"]==[0]*6
                assert chosen["library"]==tail["library"] and chosen["rows"]==6096 and chosen["mode"]==TAIL_MODE
                assert all(mb["source"][k]==sha(HERE/k) for k in
                           ("decode_bridge.py","tail_live.py","tail_wave.py","down_tail.hip","pv_model.py","bridge_check.py"))
            if "--norm-router" in a.args:
                norm=po["norm_router"]
                assert norm["rows"]==6096 and norm["layers"]==list(range(48)) and norm["checked"]
                assert norm["selected_logit_changes"]==norm["weight_changes"]==norm["rank_order"]==0
                assert norm["changed_outputs"]==[0]*4 and 0<=norm["max_row_l2"]<.01
                assert all(mb["source"][k]==sha(HERE/k) for k in
                           ("decode_bridge.py","norm_router.py","norm_live.py","pv_model.py"))
            if "--hidden-qkv" in a.args:
                hidden=po["hidden_qkv"]
                assert hidden["verified"] and hidden["shadow"] and hidden["rows"]==47*127
                assert hidden["changes"]==[0]*6 and hidden["layers"]==list(range(1,48))
                assert all(mb["source"][k]==sha(HERE/k) for k in ("hidden_live.py","norm_qkv.py","pv_model.py"))
            if ranked:
                assert all(mb["source"][k]==sha(HERE/k) for k in ("rank_live.py","rank_gate_replay.py","route_live.py"))
                check=po["ranking"]
                assert check["binary"]==dict(mode=modes["gate"],sha256=sha(code),symbol="rank_wave_mv")
                assert check["verified"] and check["expert_mismatch"]==0 and check["steps"]==6096
                assert 0<=check["max_l2"]<1.e-5
            if modes.get("gate",0)>=40:
                assert all(mb["source"][k]==sha(HERE/k) for k in
                           ("panel_storage.py","panel_contract.py","gate_panel.py","moe_live.py"))
            base+="cp "+shlex.quote(str(folder/"mv-audit.json"))+' "$out/mv-checked.json"\n'
        else:
            assert "--mv-shadow" in a.args and a.action=="model"
    if a.route_proof:
        assert a.action in ("model", "stage") and a.verified
        trace = a.route_proof.resolve(strict=True)
        verified = json.loads((trace / "run.json").read_bytes())
        result = json.loads((trace / "route-audit.json").read_bytes())
        assert result["verified"] and result["rows"] == 48*127 and result["replays"] == 127
        assert result["calls"] == 48 and result["worst_l2"] < .01 and result["native_id_mismatch"] == 0
        assert all(verified["source"][f] == sha(HERE / f)
                   for f in ("route_live.py", "route_device.py", "route_replay.py"))
        assert (trace / "device.txt").read_text() == (a.verified / "device.txt").read_text()
        assert Path((trace / "device.txt").read_text().split()[1]) == a.gpu
        base += "cp " + shlex.quote(str(trace / "route-audit.json")) + ' "$out/route-proof.json"\n'
    if a.moe_proof:
        assert a.action in ("model", "stage") and a.verified
        src = a.moe_proof.resolve(strict=True)
        report = json.loads((src / "moe.json").read_bytes())
        verified = json.loads((src / "run.json").read_bytes())
        assert all(verified["source"][n] == sha(HERE / n)
                   for n in ("moe_next.py", "moe_replay.py", "moe_row.py", "moe_stream.py", "down_stream.py",
                             "panel_contract.py", "gate_panel.py"))
        assert (src / "device.txt").read_text() == (a.verified / "device.txt").read_text()
        assert Path((src / "device.txt").read_text().split()[1]) == a.gpu
        assert report["complete"] and report["correct"]["mix256"] and len(report["tests"]) == 4
        assert all(r["with_mix"]["check"]["mix256"]["out_exact"] for r in report["tests"])
        assert len({r["mix256"]["sha256"] for r in report["tests"]}) == 1
        base += "cp " + shlex.quote(str(src / "moe.json")) + ' "$out/moe-proof.json"\n'
    if study is not None:
        base += study.stage(a, commands)
    if a.action in commands:
        base += (
            "docker_case "
            + shlex.join(commands[a.action] + ([] if a.action in ("micro", "resident") else a.args))
            + "\n"
        )
    run = subprocess.run(["bash", "-c", base, str(REPLAY), "operators", str(out), str(a.gpu)])
    if run.returncode:
        raise SystemExit(run.returncode)


if __name__ == "__main__":
    launch()
