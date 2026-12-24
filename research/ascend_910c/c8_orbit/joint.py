"""Opt-in per-layer crossover. Keep Orbit's ABI separate from BF16 S8."""

import os
from pathlib import Path
import shutil

OUTER = [0, 1, 42, 43, 44, 45, 46, 47]
PVRW = "2c5c48c6ca093524c58860cb6e457648a582bce94c9038886f19ab253db081aa"


def install(m, stage, cfg, study):
    if "C8_PVRW_WORK" not in os.environ:
        return
    if not os.environ["C8_PVRW_WORK"]:
        raise ValueError("Empty C8_PVRW_WORK")
    work = Path(os.environ["C8_PVRW_WORK"]).resolve(strict=True)
    plan = cfg["fusion_policy"]
    if (
        not plan.get("fp16_scores")
        or sorted(cfg["float_layers"]) != OUTER
        or plan["extra_fp"]
        or study.verified_host
        or study.parts_shadow
        or study.kv != "static"
        or cfg.get("paired_phases")
        or cfg.get("vector_trial")
    ):
        raise ValueError(
            "Use the static wide Orbit policy without a previously certified host signature"
        )
    sha = m.check_build(work)
    record = m.read(work / "operator.json")
    path = Path(record["report"])
    if (
        sha != PVRW
        or record["kernel"] != sha
        or record["board"] != study.board
        or m.digest(path) != record["sha256"]
    ):
        raise ValueError("Need verified PVRW448 replay on the selected board")
    report = m.read(path)
    if report["board"] != study.board or report["die"] != 2 * study.board:
        raise ValueError("Operator replay device mismatch")
    m.check_operator(report, sha)
    obj = stage / "zw.o"
    shutil.copyfile(work / "objects/shared-s8.o", obj)
    if m.digest(obj) != sha:
        raise ValueError("PVRW448 changed during staging")
    patch(m, stage, cfg)
    cfg["zw"] = dict(
        sha=sha,
        layers=OUTER,
        contexts=[24576, 32768],
        validation=record["sha256"],
        grid=[64, 7, 1],
        expanded_layers=8,
    )


def patch(m, stage, cfg):
    counts = cfg["calls_expected"]["guard"]
    if counts["control16"] != 24:
        raise ValueError("Unexpected protected layer schedule")
    counts.update(control16=8, zw=16)
    joint = stage / "c8_live_joint.py"
    probe = stage / "live_probe.py"
    policy = stage / "layer_plan.py"
    bench = stage / "bench_c8_vllm_32k.py"
    edit = m.replace_once
    m.stage_s8_grid(stage, PVRW, "zw")
    anchor = '        binaries["control16"] = Path("/mid-ab/control16.o")'
    edit(joint, anchor, anchor + '\n        binaries["zw"] = Path("/mid-ab/zw.o")')
    # Restore C8's original full V expansion at 16K, once per protected layer.
    # Shadow already expands V for its frozen comparator.
    skip = "live_probe.MODE not in ('int8','inner16','guard','orbit8')"
    edit(
        joint, skip, f"({skip} or (live_probe.MODE == 'guard' and layer_id in {OUTER}))"
    )
    expected = '0 if label.startswith(("pv-int8-","pv-inner16-","pv-guard-","pv-orbit8-")) else LAYERS'
    edit(bench, expected, '8 if label.startswith("pv-guard-") else ' + expected)
    for ctx in (24576, 32768):
        key = f'"{ctx}": state["shared_ids"]['
        edit(
            bench,
            key + '"control16" if label.startswith("pv-guard-")',
            key + '"zw" if label.startswith("pv-guard-")',
        )
    if "floating_calls" in bench.read_text():
        edit(
            bench,
            "fp = {pv_cfg['inner_sha'],pv_cfg['inner_mid_sha']}",
            "fp = {pv_cfg['inner_sha'],pv_cfg['inner_mid_sha'],pv_cfg['zw']['sha']}",
        )
    edit(
        policy,
        '            return "control" + suffix',
        '            return "zw" if context > 16384 else "control" + suffix',
    )
    edit(
        policy,
        '    if chosen.startswith("mix"):',
        '    if chosen == "zw":\n        return cfg["zw"]["sha"]\n    if chosen.startswith("mix"):',
    )
    # Unlike a PagedInt8PVLink, an S8 link consumes the expanded values.
    # Count calls at the linked launch, never infer a hit just from the policy.
    edit(
        probe,
        "    before = link.launches\n    buf =",
        '    before = getattr(shared, "zw_launches", 0) if custom == "zw" else link.launches\n    buf =',
    )
    edit(
        probe,
        "    assert link.launches == before + 1",
        '    assert (shared.zw_launches if custom == "zw" else link.launches) == before + 1',
    )
    edit(
        probe,
        '    if MODE == "shadow" and CFG.get("no_expand"):',
        '    if MODE == "shadow" and CFG.get("no_expand") and custom != "zw":',
    )
    # Use frozen S8 for S8 score checks. Orbit still compares against F16 scores.
    edit(
        probe,
        '        if context>16384:\n            assert base=="s8" and custom.endswith("16")',
        '        if context>16384 and custom != "zw":\n            assert base=="s8" and custom.endswith("16")',
    )
    edit(
        probe,
        '    row["reference_abi"]="f16"',
        '    row["reference_abi"]="s8" if custom == "zw" else "f16"',
    )
    for path in (policy, probe, bench, joint, stage / "c8_shared_prefill.py"):
        compile(path.read_text(), str(path), "exec")
