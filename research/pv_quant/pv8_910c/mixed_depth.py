"""Optional static per-layer policy for the 910C mixed PV kernels.

Pick depths on unscored activations. The map is frozen before any live
run of this policy. Never inspect prompts, answers, or generated IDs for
the selection. The code and reports of the uniform-depth runs stay intact.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

from matched_fast import ABI, D3_CENTER, D6_CENTER, PINS, copy_checked
from run import REPLAY, digest

BASE = Path(__file__).resolve().parent
ROOT = BASE / "diagnostics"


def plan():
    cfg = json.loads((ROOT / "mixed" / "plan.json").read_text())
    table = ROOT / "articles" / "cases.csv"
    assert hashlib.sha256(table.read_bytes()).hexdigest() == cfg["source_table"]
    assert cfg["threshold"] == 0.005
    with table.open(encoding="utf8") as fp:
        keys = {
            (int(r["rank"]), r["context"], int(r["layer"])): float(r["d3_l2"])
            for r in csv.DictReader(fp)
        }
    assert len(keys) == 2 * 2 * 48
    layers = {
        ctx: [
            layer
            for layer in range(48)
            if max(keys[r, ctx, layer] for r in (0, 1)) >= cfg["threshold"]
        ]
        for ctx in ("24576", "32768")
    }
    assert layers == cfg["layers"]
    assert 47 not in layers["24576"] and 47 not in layers["32768"]
    assert (
        cfg["digests"]["long"] == PINS["pv8"]
        and cfg["digests"]["short"] == PINS["three"]
    )
    return cfg


def depth(layer, context, policy):
    return 6 if layer in policy["layers"].get(str(context), ()) else 3


def expected(pv, layer, ctx):
    if ctx == 16384:
        return pv["mid_sha"]
    return pv["sha"] if depth(layer, ctx, pv["depth_policy"]) == 6 else pv["three_sha"]


def patch_live(m, stage, args, cfg, short):
    assert args.no_expand and set(args.layers) == set(range(48))
    rules = plan()
    assert rules["digests"]["mid"] == cfg["mid_sha"] and cfg["sha"] == PINS["pv8"]
    assert cfg["center_sha256"] == D6_CENTER and not cfg["wide"]
    previous = short / REPLAY
    spec = m.read(previous / "report.json")
    assert spec["completed"] and spec["config"]["board"] == cfg["board"]
    assert (
        spec["sha256"][args.name] == PINS["three"]
        and spec["sha256"]["s8"] == m.BASELINE
    )
    assert not spec["config"]["wide"] and not spec["config"]["mid"]
    for r in ("0", "1"):
        for case in ("normal", "stress", "boundary"):
            v = spec["ranks"][r][case][args.name]
            assert v["rejection_exact"] and not v["flag_diff"]
    source = previous / "input"
    assert (
        digest(source / "c8_paged_int8_pv_runtime.py")
        == digest(stage / "c8_paged_int8_pv_runtime.py")
        == ABI
    )
    copy_checked(source / (args.name + ".o"), stage / "pv3.o", PINS["three"])
    copy_checked(source / "center_runtime.py", stage / "center_d3.py", D3_CENTER)
    # The two Center implementations differ only in the placement of the
    # triangular mask. Reuse a single V preparation, bind each ABI separately.
    earlier = (stage / "center_d3.py").read_text()
    assert (
        earlier.replace("(24 if wide else 12) * 1024**2", "24 * 1024**2")
        == (stage / "center_runtime.py").read_text()
    )
    cfg.update(depth_policy=rules, three_sha=PINS["three"], three_center=D3_CENTER)
    m.save(stage / "pv_config.json", cfg)
    m.replace_once(
        stage / "c8_live_joint.py",
        '        binaries["pv16"] = Path("/mid-ab/pv16.o")',
        """        binaries["pv16"] = Path("/mid-ab/pv16.o")
        binaries["pv3"] = Path("/mid-ab/pv3.o")""",
    )
    live = stage / "live_probe.py"
    m.replace_once(
        live,
        '["pv", "pv16"] if CFG.get("mid_sha")',
        '["pv", "pv16", "pv3"] if CFG.get("mid_sha")',
    )
    m.replace_once(
        live,
        '            center.bind(link, wide=(name == "pv16" or CFG["wide"]))',
        """            if name == "pv3":
                from center_d3 import Center as ThreePage
                ThreePage.bind(center,link,wide=False)
            else:
                center.bind(link, wide=(name == "pv16" or CFG["wide"]))""",
    )
    m.replace_once(
        live,
        '    custom = "pv16" if context == 16384 else "pv"',
        '''    if context == 16384:
        custom = "pv16"
    else:
        custom = "pv" if layer in CFG["depth_policy"]["layers"][str(context)] else "pv3"''',
    )
    bench = stage / "bench_c8_vllm_32k.py"
    m.replace_once(
        bench,
        "pv_cfg['mid_sha' if c==16384 else 'sha']",
        "pv_cfg['mid_sha' if c==16384 else ('sha' if i in pv_cfg['depth_policy']['layers'][str(c)] else 'three_sha')]",
    )
    # Existing C8 metadata reports only the final layer's object. The
    # independent per-layer trace above still checks all 144 dispatches.
    for c in (24576, 32768):
        key = f'"{c}": state["shared_ids"]["pv" if label.startswith("pv-int8-")'
        m.replace_once(bench, key, key.replace('["pv"', '["pv3"'))
    for f in (bench, live, stage / "c8_live_joint.py"):
        compile(f.read_text(), str(f), "exec")


def main():
    import live

    if len(sys.argv) < 3 or sys.argv[1] not in ("primary", "reverse"):
        raise SystemExit(
            "mixed_depth.py primary|reverse THREE_WORK SIX_WORK --mid MID_WORK ..."
        )
    order = sys.argv.pop(1)
    short = Path(sys.argv.pop(1)).resolve(strict=True)
    original = live.patch

    def patched(m, stage, args, cfg):
        original(m, stage, args, cfg)
        patch_live(m, stage, args, cfg, short)

    live.patch = patched
    if order == "primary":
        live.main()
    else:
        import score_repeat

        score_repeat.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
