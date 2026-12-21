"""Rebuild the PV8 kernel from source, then run the private 910C C8 graph harness."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = Path("/data/flagos-qwen3-int8-2507/reports")
FROZEN = REPORTS / "quant-attention-resume-Jt8gkS"
REPLAY = "c8-paged-int8-pv-replay-v11"
BUILD = "c8-paged-int8-pv-build-v12"
SCRIPT = "run-c8-paged-int8-pv-build.sh"
FIXED_SHA = "792c8a8ad9539e7121374d81dbb656978c237cd6fc257108d98f6597aa52fa2a"
PINS = {
    "run-replay.sh": "6fdd8626b5ebbcbf73cd1a78af3fcf8596798b7178c894b09c85e4712b1cb113",
    "bench_c8_paged_int8_pv.py": "023edd0d1d273455c978d0ba84b9242a347b19bf98e41ee3361d9c4bfa430291",
    "bench_c8_probability_order.py": "fa4eeb43bc4427aa964ddfc25ff6e3cf8fd02616e038a9c2e1d34932e040adb4",
    "c8_paged_int8_pv_runtime.py": "cd1971874696f16e4b8e48dcbf6586708e1b1b9630889698b83a1676e5f4ff41",
    "c8_shared_prefill.py": "dea4efffca7be04cda4ea3b614c056781efefc2eb4605c23c4df3b3c43eca10b",
    SCRIPT: "b5b9c1dc7f6f671d1546b510066db495b2c651b46918d88bef888cb7026c636e",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected C8 revision in {path.name}: {old!r}")
    path.write_text(text.replace(old, new))


def inputs(
    board,
    wide,
    overlap,
    private=False,
    defines="",
    advance=False,
    page_table=None,
    vector_case=None,
):
    for key, value in PINS.items():
        path = FROZEN / (BUILD if key == SCRIPT else REPLAY) / "input" / key
        if digest(path) != value:
            raise RuntimeError(f"Frozen C8 input changed: {path}")
    root = Path(tempfile.mkdtemp(prefix="quant-attention-resume-pv-", dir=REPORTS))
    print("WORK", root, flush=True)
    for entry in FROZEN.iterdir():
        if entry.is_dir() and entry.name not in (BUILD, REPLAY):
            (root / entry.name).symlink_to(entry, target_is_directory=True)
    stage = root / REPLAY / "input"
    shutil.copytree(FROZEN / REPLAY / "input", stage)
    launcher = stage / "run-replay.sh"
    # Checkpoint-heavy captures can take longer to stage on a shared host.
    # Change time limits in our temporary replay script only. Keep the
    # board lock, idle-device checks, mounts and benchmark path unchanged.
    replace(
        launcher, "flock -w 1000 9", "flock -w 7200 9" if private else "flock -w 3600 9"
    )
    if private and page_table:
        replace(launcher, "flock -w 7200 9", "flock -w 14400 9")
    replace(launcher, "15s 330s docker run", "15s 900s docker run")
    if private:
        # Only for an isolated single-board research replay. Do not touch
        # the shared runner or its lock. Verify both dies before allocation.
        replace(
            launcher,
            "logs/ascend-baselines.lock",
            f"logs/pv-private-board-{board}.lock",
        )
    die = 2 * board
    replace(launcher, "$1==1 && $2==0 && $3==2", f"$1=={board} && $2==0 && $3=={die}")
    replace(launcher, "proc-mem -i 1 ", f"proc-mem -i {board} ")
    replace(launcher, "ASCEND_VISIBLE_DEVICES=2 ", f"ASCEND_VISIBLE_DEVICES={die} ")
    replace(stage / "bench_c8_paged_int8_pv.py", "logical_die=2", f"logical_die={die}")
    abi = stage / "c8_paged_int8_pv_runtime.py"
    replace(abi, "BAND = 1024", "BAND = 512")
    replace(abi, "SITES * 2 * (2 * SCORE_BYTES", "SITES * 3 * (2 * SCORE_BYTES")
    build = root / BUILD
    source = build / "input"
    shutil.copytree(
        HERE / "kernels", source, ignore=shutil.ignore_patterns("__pycache__")
    )
    if page_table:
        import phase_pages

        phase_pages.specialize(source / "c8_paged_int8_pv_vector.cce", page_table)
    if vector_case:
        import page_pipeline
        import tile_order
        import vector_issue
        import vector_lanes
        import vector_study
        import wave_study

        wave_study.register()
        tile_order.specialize(source / "lower_c8_paged_int8_pv.py", vector_case)
        vector_study.specialize(source / "c8_paged_int8_pv_vector.cce", vector_case)
        vector_lanes.specialize(source / "c8_paged_int8_pv_vector.cce", vector_case)
        vector_issue.specialize(source / "c8_paged_int8_pv_vector.cce", vector_case)
        page_pipeline.specialize(source, vector_case)
        wave_study.specialize(source, vector_case)
    if advance:
        replace(
            source / "lower_c8_paged_int8_pv.py", "ADVANCE = False", "ADVANCE = True"
        )
        defines += "#define PV_ADVANCE 1\n"
    if defines:
        header = source / "c8_paged_int8_pv_layout.h"
        header.write_text(defines + header.read_text())
    if wide:
        header = source / "c8_paged_int8_pv_layout.h"
        header.write_text(
            "#define PV8_WIDE_QK 1\n"
            + ("#define PV8_OVERLAP 1\n" if overlap else "")
            + header.read_text()
        )
    sh = source / SCRIPT
    shutil.copyfile(FROZEN / BUILD / "input" / SCRIPT, sh)
    replace(sh, 'flagos-$(basename "$output")', 'flagos-$(basename "$root")-build')
    subprocess.run(["bash", str(sh), str(root), str(build)], check=True)
    (build / "driver.status").write_text("0\n")
    binary = build / "paged-int8-pv.o"
    shutil.copyfile(binary, stage / "pv8.o")
    assert digest(binary) == digest(stage / "pv8.o")
    print("BUILD", "pv8", digest(binary), flush=True)
    return root, stage


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--board", required=True, type=int, choices=range(8))
    args.add_argument(
        "--rounds", type=int, default=60, choices=range(1, 101), metavar="N"
    )
    args.add_argument("--only-build", action="store_true")
    args.add_argument(
        "--context",
        type=int,
        choices=(16384, 24576, 32768),
        default=32768,
        help="16K uses FP16 scores, 24K is standalone, 32K includes 24K on panel replay",
    )
    args.add_argument(
        "--profile",
        action="store_true",
        help="Record pipeline counters after graph timings",
    )
    args.add_argument(
        "--panel", type=Path, help="Replay a private live.py --capture --raw directory"
    )
    args.add_argument(
        "--export-all",
        action="store_true",
        help="Export all 8192 query results per rank/layer/context",
    )
    args.add_argument(
        "--score-pair",
        action="store_true",
        help="Include the original narrow score candidate in an isolated 32K --wide --overlap run.",
    )
    args.add_argument(
        "--wide",
        action="store_true",
        help="Preserve FP16 scores after INT8 QK also at 24K and 32K",
    )
    args.add_argument(
        "--overlap",
        action="store_true",
        help="Overlap half a wide score DMA with the preceding Vector page",
    )
    args.add_argument(
        "--panel-rounds",
        type=int,
        default=0,
        choices=range(31),
        metavar="N",
        help="On captured layers, also time N rotated graph replays including the full V staging step",
    )
    args.add_argument(
        "--raw-control",
        action="store_true",
        help="Also stage all projected BF16 V directly for the same C8 FP16 score binary in panel mode",
    )
    args.add_argument(
        "--private",
        action="store_true",
        help="Use a board-local queue in the isolated research replay",
    )
    args.add_argument(
        "--tune",
        type=str,
        nargs="+",
        default=[],
        help="One or more 3 to 6 bit settings for block max, block sum, pipelined edge DMA, sign, broadcast, pairwise denominator. First is pv8.",
    )
    args.add_argument(
        "--extra-panels",
        type=Path,
        nargs="+",
        default=[],
        help="Repeat all layers on additional private C8 captures. Only the first panel exports to CPU.",
    )
    args.add_argument(
        "--diagnose",
        action="store_true",
        help="Invasive serialized AIV clock probes. Do not report these as uninstrumented speed.",
    )
    args.add_argument(
        "--float-control",
        action="store_true",
        help="Also profile an all-FP16 PV control with the same QK and denominator.",
    )
    args.add_argument(
        "--ablate",
        action="store_true",
        help="Real-input panel only. Include boundary and rounding ablations.",
    )
    args.add_argument(
        "--advance-tiles",
        action="store_true",
        help="Overlap next QK with the previous tile drain; include exact v2 controls.",
    )
    args.add_argument(
        "--fixed-control",
        type=Path,
        help="32K comparison only. Replay archived fixed-gain deep.o against the same C8, v3, and full-float PV.",
    )
    import phase_pages
    import phase_policy

    args.add_argument(
        "--thresholds",
        choices=phase_pages.CHOICES,
        default=phase_policy.DEFAULT,
        help="Choose the P rounding policy and the corresponding page schedule.",
    )
    args.add_argument(
        "--phase-controls",
        action="store_true",
        help="Compare orbit to legacy, 128-column rotation, and eight-page rotation.",
    )
    import schedule_peer
    import wave_study

    args.add_argument(
        "--peer-schedule",
        choices=list(wave_study.register()),
        help="Use one orbit schedule for pv8 and inner16 in a layer-order, fixed-control or full-panel run.",
    )
    args.add_argument(
        "--vector-study",
        nargs="+",
        choices=list(wave_study.register()),
        help="Add bit-exact Vector scheduling probes to a standalone orbit run.",
    )
    args.add_argument(
        "--layer-order",
        type=int,
        default=0,
        metavar="ROUNDS",
        help="Replay 48 complete graphs per timing sample including the eight protected layers.",
    )
    opts = args.parse_args()
    if opts.peer_schedule:
        full_panel = bool(
            opts.panel
            and opts.export_all
            and not opts.extra_panels
            and not opts.fixed_control
            and not opts.layer_order
        )
        if (
            opts.vector_study
            or not opts.advance_tiles
            or opts.thresholds != "orbit"
            or opts.phase_controls
            or sum(map(bool, (opts.layer_order, opts.fixed_control, full_panel))) != 1
        ):
            args.error(
                "Use --peer-schedule with orbit and exactly one of --layer-order, --fixed-control or "
                "--panel --export-all, without --phase-controls or --vector-study."
            )
        peer = schedule_peer.describe([opts.peer_schedule], opts.context)
    if opts.layer_order:
        n = 5 + len(opts.vector_study or [])
        if (
            opts.thresholds != "orbit"
            or opts.panel
            or opts.phase_controls
            or opts.fixed_control
            or not n <= opts.layer_order <= 50
            or opts.layer_order % n
        ):
            args.error(
                "Layer order needs balanced complete orbit replay groups (at most 50)."
            )
    if opts.vector_study and (
        opts.thresholds != "orbit"
        or opts.phase_controls
        or opts.fixed_control
        or (
            opts.panel
            and (
                len(opts.vector_study) != 1
                or not opts.export_all
                or opts.extra_panels
                or opts.panel_rounds
            )
        )
        or len(set(opts.vector_study)) != len(opts.vector_study)
    ):
        args.error(
            "Use distinct orbit probes or a single --panel with one probe and --export-all."
        )
    if opts.phase_controls and opts.thresholds != "orbit":
        args.error("--phase-controls requires --thresholds orbit")
    if opts.thresholds != phase_policy.DEFAULT and (
        not opts.advance_tiles or opts.only_build
    ):
        args.error(
            "Nondefault P rounding tables require a v3 replay with --advance-tiles."
        )
    if opts.fixed_control:
        if (
            not opts.advance_tiles
            or opts.context != 32768
            or opts.only_build
            or opts.export_all
        ):
            args.error(
                "--fixed-control requires --context 32768 --advance-tiles; no export-all"
            )
        fixed_control = opts.fixed_control.resolve(strict=True)
        if REPORTS not in fixed_control.parents or digest(fixed_control) != FIXED_SHA:
            args.error(
                "Expected a fixed-gain control matching the 910C deep/replicate archive"
            )
    if opts.advance_tiles and (
        not opts.float_control
        or opts.wide
        or opts.ablate
        or opts.tune
        or opts.raw_control
        or opts.diagnose
    ):
        args.error(
            "--advance-tiles requires --float-control with standard score formats"
        )

    if opts.ablate and (
        not opts.panel
        or opts.tune
        or opts.raw_control
        or opts.only_build
        or opts.export_all
        or opts.diagnose
    ):
        args.error("--ablate requires a normal --panel with no tune or full exports")
    if opts.float_control and (opts.diagnose or len(opts.tune) > 1):
        args.error("Use the controlled pair alone or with one tune setting.")
    if opts.diagnose and (opts.profile or opts.panel or len(opts.tune or []) > 1):
        args.error("Clock probes require a single standalone build")
    if opts.extra_panels and not opts.panel:
        args.error("--extra-panels requires --panel")
    if opts.tune:
        if len(set(opts.tune)) != len(opts.tune) or not all(
            re.fullmatch("[01]{3,6}", x) for x in opts.tune
        ):
            args.error("tune codes must be distinct 3 to 6 bit settings")
        if len(opts.tune) > 1 and (opts.panel or opts.only_build):
            args.error("one tune setting per panel or build")
    if opts.panel_rounds and not opts.panel:
        args.error("--panel-rounds requires --panel")
    if opts.export_all and not opts.panel:
        args.error("--export-all requires --panel")
    if opts.panel and opts.profile:
        args.error("profile is for the standalone pair")
    if opts.context == 24576 and (opts.panel or opts.diagnose):
        args.error(
            "Use --context 32768 for multi-layer 24K+32K panels or clock diagnostics"
        )
    mid = opts.context == 16384
    if opts.score_pair and (
        opts.context != 32768
        or not opts.wide
        or not opts.overlap
        or opts.panel
        or opts.diagnose
        or opts.tune
        or opts.only_build
        or opts.float_control
    ):
        args.error(
            "--score-pair needs a standalone --wide --overlap tail run without other variants"
        )
    wide = mid or opts.wide
    if opts.raw_control and not (opts.panel and wide):
        args.error("--raw-control requires --panel and FP16 scores")
    if opts.overlap and not wide:
        args.error("overlap is specific to FP16 scores")
    cfg = {
        "center_sha256": digest(HERE / "center_runtime.py"),
        "mid": mid,
        "private": opts.private,
        "diagnose": opts.diagnose,
        "wide": wide,
        "overlap": opts.overlap,
        "names": ["pv8"],
        "advance_tiles": opts.advance_tiles,
        "board": opts.board,
        "ranks": [0, 1],
        "contexts": [opts.context] if opts.context != 32768 else [24576, 32768],
        "standalone_context": None if opts.panel else opts.context,
        "rounds": opts.rounds,
        "export": True,
        "export_all": opts.export_all,
        "guard_test": True,
        "vendor": not opts.panel,
        "ready": True,
        "profile": (["f16"] if mid else (["s8", "f16"] if wide else ["s8"])) + ["pv8"]
        if opts.profile
        else [],
    }
    if opts.layer_order:
        import layer_order

        cfg.update(layer_order=opts.layer_order, order_source=layer_order.signature())
    if opts.thresholds != phase_policy.DEFAULT:
        cfg.update(
            thresholds=opts.thresholds,
            threshold_sha256=phase_pages.fingerprint(opts.thresholds),
            page_source=digest(HERE / "phase_pages.py"),
            threshold_source=digest(HERE / "phase_policy.py"),
        )
    panel = opts.panel.resolve(strict=True) if opts.panel else None
    if panel:
        panels = [panel] + [p.resolve(strict=True) for p in opts.extra_panels]
        if len(set(panels)) != len(panels):
            args.error("duplicate input panel")
        for selected in panels:
            if (
                not re.fullmatch(r"[/A-Za-z0-9_.-]+", str(selected))
                or REPORTS not in selected.parents
            ):
                args.error("panel must be a local private C8 capture")
            for rank in range(2):
                for layer in range(48):
                    for file in ("cache", "value"):
                        if not (
                            selected / f"pv-r{rank}" / f"{file}-{layer}.pt"
                        ).is_file():
                            raise FileNotFoundError((selected, rank, layer, file))
        cfg["extra_panels"] = [str(p) for p in panels[1:]]
        cfg["panel"] = str(panel)
        cfg["panel_rounds"] = opts.panel_rounds
        cfg["raw_control"] = opts.raw_control

    def build(
        setting, floating=False, modifiers="", prior=False, table=None, vector_case=None
    ):
        defines = "".join(
            f"#define PV_{k} {v}\n"
            for k, v in zip(
                [
                    "BLOCK_MAX",
                    "BLOCK_SUM",
                    "EDGE_DMA",
                    "OFFSET",
                    "BROADCAST",
                    "PAIR_DEN",
                ],
                setting,
            )
        )
        defines += modifiers
        if floating:
            defines += "#define PV_INNER_FLOAT 1\n"
        if opts.diagnose:
            defines += "#define FLAGOS_PAGED_TIMING 1\n"
        table = table or opts.thresholds
        return inputs(
            opts.board,
            wide,
            opts.overlap,
            opts.private,
            defines,
            opts.advance_tiles and not prior,
            table
            if (not floating or vector_case) and table in phase_pages.PAGED
            else None,
            vector_case,
        )

    if opts.tune:
        cfg["tune"] = opts.tune
    if opts.peer_schedule:
        cfg["peer_schedule"] = peer
    root, stage = build(
        opts.tune[0] if opts.tune else "", vector_case=opts.peer_schedule
    )
    for setting in opts.tune[1:]:
        name = "alt" + setting
        alt, other = build(setting)
        shutil.copyfile(other / "pv8.o", stage / (name + ".o"))
        cfg["names"].append(name)
        if opts.profile:
            cfg["profile"].append(name)
        print("ALT", name, alt, flush=True)
    if opts.float_control:
        ctl, other = build(
            opts.tune[0] if opts.tune else "",
            floating=True,
            vector_case=opts.peer_schedule,
        )
        shutil.copyfile(other / "pv8.o", stage / "inner16.o")
        cfg["names"].append("inner16")
        if opts.profile:
            cfg["profile"].append("inner16")
        print("ALT", "inner16", ctl, flush=True)
    if opts.advance_tiles:
        for name in ("prior8", "prior16"):
            ctl, other = build("", floating=name == "prior16", prior=True)
            shutil.copyfile(other / "pv8.o", stage / (name + ".o"))
            cfg["names"].append(name)
            if opts.profile:
                cfg["profile"].append(name)
            print("ALT", name, ctl, flush=True)
    if opts.vector_study:
        cfg.update(schedule_peer.describe(opts.vector_study, opts.context))
        if opts.panel:
            cfg["panel_trial"] = opts.vector_study[0]
        for name in opts.vector_study:
            variant, other = build("", vector_case=name)
            shutil.copyfile(other / "pv8.o", stage / (name + ".o"))
            cfg["names"].append(name)
            if opts.profile:
                cfg["profile"].append(name)
            print("ALT", name, variant, flush=True)
    if opts.phase_controls:
        cfg["phase_controls"] = {"legacy": "legacy", "rotate": "rotate", "roll": "roll"}
        cfg["control_tables"] = {}
        for mode in cfg["phase_controls"]:
            if mode == "rotate":
                # Identical machine code, independent centers and offset tables.
                shutil.copyfile(stage / "legacy.o", stage / "rotate.o")
            else:
                ctl, other = build("", table=mode)
                shutil.copyfile(other / "pv8.o", stage / (mode + ".o"))
                print("ALT", mode, ctl, flush=True)
            cfg["control_tables"][mode] = phase_pages.fingerprint(mode)
            cfg["names"].append(mode)
        phase_pages.validate(cfg)
    if opts.score_pair:
        alt, other = inputs(opts.board, False, False, opts.private, "")
        shutil.copyfile(other / "pv8.o", stage / "narrow.o")
        print("ALT", "narrow", alt, flush=True)
        cfg["score_pair"] = True
        cfg["names"].append("narrow")
        if opts.profile:
            cfg["profile"].append("narrow")
    if opts.ablate:
        # Historical and current pages independently toggled. Leave the gains,
        # affine rounding, FP denominator and the causal mask unchanged.
        cfg["ablation"] = True
        for name, flags in {
            "all8": "#define PV_FIRST 0\n#define PV_RECENT 0\n",
            "first_only": "#define PV_RECENT 0\n",
            "recent_only": "#define PV_FIRST 0\n",
            "uniform": "#define PV_NO_PHASE 1\n",
        }.items():
            arm, other = build("", modifiers=flags)
            shutil.copyfile(other / "pv8.o", stage / (name + ".o"))
            cfg["names"].append(name)
            print("ALT", name, arm, flush=True)
    if opts.fixed_control:
        target = stage / "deep.o"
        shutil.copyfile(fixed_control, target)
        assert digest(target) == FIXED_SHA
        cfg["fixed_control"] = FIXED_SHA
        cfg["names"].append("deep")
        cfg["contexts"] = [32768]
        if opts.profile:
            cfg["profile"].append("deep")
    if opts.only_build:
        return
    launcher = stage / "run-replay.sh"
    for name in [
        "sweep_device.py",
        "guard_policy.py",
        "layer_order.py",
        "center_runtime.py",
        "phase_policy.py",
        "phase_pages.py",
        "panel.py",
        "raw_value.py",
        "contract.py",
    ]:
        shutil.copyfile(HERE / name, stage / name)
    if panel:
        key = '-v "$input:/variant:ro"'
        mounts = "".join(f'-v "{p}:/live{i}:ro" ' for i, p in enumerate(panels))
        replace(launcher, key, mounts + key)
    entry = "panel.py" if panel else "sweep_device.py"
    replace(launcher, "/variant/bench_c8_paged_int8_pv.py", "/variant/" + entry)
    (stage / "sweep.json").write_text(json.dumps(cfg))
    print("REPLAY", root, flush=True)
    subprocess.run(["bash", str(launcher), str(root)], check=True)
    report = json.loads((stage.parent / "report.json").read_text())
    assert report["completed"] and report["sha256"]["pv8"] == digest(stage / "pv8.o")
    print("RESULT", stage.parent / "report.json", flush=True)


if __name__ == "__main__":
    main()
