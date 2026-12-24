"""Offline integration test on the actual pinned worker templates. No kernel timing."""

# ruff: noqa: E402
from collections import Counter
from pathlib import Path
import runpy
import textwrap
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

root = Path(sys.argv[1]).resolve()
f = root / "research/pv_quant/fusion910c"
b = root / "backends/ascend_910c/replay"
sys.path[:0] = [
    str(f),
    str(f.parent / "protected910c"),
    str(root / "benchmarks/ascend_910c"),
]
import attention as m
import dispatch
import live
import joint
import wide_guard
import layer_plan
import study as harness
import tables
import tasks
import os


def scores(m, study, cfg, checked):
    plan = cfg["fusion_policy"]
    plan["fp16_scores"] = True
    for ctx in ("24576", "32768"):
        plan["series"][ctx] = dict(plan["series"]["16384"])


def check_launch(stage, sha):
    source = (stage / "c8_shared_prefill.py").read_text()
    body = source[
        source.index("        class SharedLink:") : source.index(
            "        class FallbackPack:"
        )
    ]
    launches = []
    state = SimpleNamespace(binary_ids={"zw": sha})
    scope = dict(
        state=state,
        mode="zw",
        context=32768,
        QUERY=8192,
        packed=["K8"],
        scale="fast",
        link={(64, 7, 1): lambda *args: launches.append(args)},
    )
    exec(textwrap.dedent(body), scope)
    scope["SharedLink"]()[128, 8, 1]("Q8", None, "V16", None, "words")
    assert launches == [("Q8", "K8", "V16", "fast", "words")] and state.zw_launches == 1


def run(qa):
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        runpy.run_path(str(b / "c8-prefill-swiglu-pipeline-v1/prepare_overlay.py"))[
            "stage_overlay"
        ](stage)
        shutil.copyfile(
            f.parent / "protected910c/live_probe.py", stage / "live_probe.py"
        )
        args = SimpleNamespace(
            private=True,
            thresholds="orbit",
            heldout=False,
            transfer=False,
            retrieval_panel=None,
            shift=False,
            float_qk=False,
            natural=qa,
            recall=qa,
            continuation=None,
            longbench=None,
            document_check=False,
            three_way=True,
            matched=False,
            rounds=0 if qa else 24,
        )
        cfg = dict(
            no_expand=True,
            outer_eight=True,
            thresholds="orbit",
            recall=[0, 1],
            contexts=[16384, 24576, 32768],
            layers=list(range(48)),
            mid_sha="mid",
            float_layers=joint.OUTER,
            float_mid=False,
        )
        live.patch(m, stage, args, cfg)
        study = SimpleNamespace(
            kv="static",
            assets=None,
            part=qa,
            arms="both",
            slots=True,
            free=not qa,
            mid_mode="mixed",
            extra_fp=[],
            **dict.fromkeys(
                "parts_shadow value_writer token_writer decode_writer fia reduction gate_math gate_probe route_test localize host_grid workload mass_panels verified_host trajectory projected io_pair trace_only".split(),
                False,
            ),
            keep_orbit=[15, 32, 34, 36],
            board=0,
            tail=None,
            mid=None,
            variant=None,
            mid_variant=(tmp, "r7+den+center"),
            fp16_scores=True,
        )
        with (
            patch.object(dispatch, "checked", return_value=(__file__, dict(sha="mix"))),
            patch.object(wide_guard, "verify", scores),
            patch.object(tables, "check_files", return_value=()),
            patch.object(tasks, "stage_files", return_value={"count": 1}),
            patch.dict(os.environ, {"C8_PVRW_WORK": tmp}),
            patch.object(m, "check_build", return_value=m.digest(Path(__file__))),
            patch.object(
                m,
                "read",
                side_effect=[
                    dict(
                        kernel=m.digest(Path(__file__)),
                        board=0,
                        report=__file__,
                        sha256=m.digest(Path(__file__)),
                    ),
                    dict(board=0, die=0),
                ],
            ),
            patch.object(m, "check_operator"),
            patch.object(joint, "PVRW", m.digest(Path(__file__))),
            patch.object(m, "GROUPED_S8", {m.digest(Path(__file__))}),
        ):
            (Path(tmp) / "objects").mkdir()
            shutil.copyfile(__file__, Path(tmp) / "objects/shared-s8.o")
            harness.configure(m, stage, args, cfg, study)
        check_launch(stage, cfg["zw"]["sha"])
        new = runpy.run_path(str(stage / "layer_plan.py"))
        for mode in ("frozen", "guard", "inner16", "orbit8", "shadow", "int8"):
            counts = Counter()
            for layer in range(48):
                for ctx in layer_plan.LENGTHS:
                    chosen = new["select"](cfg, mode, layer, ctx)
                    if (
                        mode in ("guard", "shadow")
                        and layer in joint.OUTER
                        and ctx > 16384
                    ):
                        assert (
                            chosen == "zw"
                            and new["proof"](cfg, mode, layer, ctx) == cfg["zw"]["sha"]
                        )
                    else:
                        assert chosen == layer_plan.select(cfg, mode, layer, ctx)
                    counts[chosen] += 1
            if mode in cfg["calls_expected"]:
                assert counts == cfg["calls_expected"][mode]
            if mode == "guard":
                assert counts == dict(zw=16, control16=8, pv16=12, mix16=108), counts
                print("QA" if qa else "timing", counts)


if not __debug__:
    sys.exit("Assertions required")
run(False)
run(True)
