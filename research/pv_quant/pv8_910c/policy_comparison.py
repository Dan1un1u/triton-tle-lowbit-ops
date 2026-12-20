"""Cycle four compiled paths in the frozen C8 engine; never use this driver for scoring."""

from __future__ import annotations

import ast
import sys
from hashlib import sha256
from pathlib import Path

# Each arm sees each position once and follows every other arm once per cycle.
ORDERS = (
    ("frozen", "int8", "int8-three", "int8-six"),
    ("int8", "int8-six", "frozen", "int8-three"),
    ("int8-six", "int8-three", "int8", "frozen"),
    ("int8-three", "frozen", "int8-six", "int8"),
)


def edits(m, stage):
    live = stage / "live_probe.py"
    bench = stage / "bench_c8_vllm_32k.py"
    m.replace_once(live, 'MODE = "frozen"', 'MODE = "frozen"\nREQUESTED = "frozen"')
    m.replace_once(
        live,
        """    global MODE
    assert mode in ("frozen", "shadow", "int8")
    MODE = mode""",
        """    global MODE, REQUESTED
    assert mode in ("frozen", "shadow", "int8","int8-three","int8-six")
    REQUESTED = mode
    MODE = "int8" if mode.startswith("int8") else mode""",
    )
    m.replace_once(live, '"mode": MODE, "hits"', '"mode": REQUESTED, "hits"')
    m.replace_once(
        live,
        '        custom = "pv" if layer in CFG["depth_policy"]["layers"][str(context)] else "pv3"',
        '''        use_long = REQUESTED == "int8-six" or (
            REQUESTED != "int8-three" and layer in CFG["depth_policy"]["layers"][str(context)]
        )
        custom = "pv" if use_long else "pv3"''',
    )

    # The existing ABI reports only layer 47's object here. The full trace below
    # checks all 48 layers, not just the last one.
    for c in (24576, 32768):
        m.replace_once(
            bench,
            f'"{c}": state["shared_ids"]["pv3" if label.startswith("pv-int8-")',
            f'"{c}": state["shared_ids"][("pv" if label.startswith("pv-int8-six-") else "pv3") if label.startswith("pv-int8-")',
        )
    m.replace_once(
        bench,
        "    modes = (pv_cfg.get('control','frozen'),'int8')",
        f"    orders = {ORDERS!r}\n    modes = orders[0]",
    )
    m.replace_once(
        bench,
        "            order = modes if i % 2 == 0 else modes[::-1]",
        "            order = orders[i % 4]",
    )
    m.replace_once(
        bench,
        "('sha' if i in pv_cfg['depth_policy']['layers'][str(c)] else 'three_sha')",
        "('sha' if mode=='int8-six' or (mode!='int8-three' and i in pv_cfg['depth_policy']['layers'][str(c)]) else 'three_sha')",
    )
    for path in (live, bench):
        ast.parse(path.read_text(encoding="utf-8"))


def main():
    import live
    from mixed_depth import patch_live

    if len(sys.argv) < 3:
        raise SystemExit(
            "policy_comparison.py THREE_WORK SIX_WORK --mid MID_WORK --rounds 16 --board BOARD --no-expand"
        )
    short = Path(sys.argv.pop(1)).resolve(strict=True)
    original = live.patch

    def patched(m, stage, args, cfg):
        assert args.rounds >= 4 and args.rounds % 4 == 0 and not args.natural
        assert not cfg.get("tasks") and not cfg.get("capture")
        original(m, stage, args, cfg)
        patch_live(m, stage, args, cfg, short)
        edits(m, stage)
        cfg["policy_order"] = list(map(list, ORDERS))
        cfg["policy_driver"] = sha256(Path(__file__).read_bytes()).hexdigest()
        cfg["policy_worker"] = m.digest(stage / "live_probe.py")
        cfg["policy_bench"] = m.digest(stage / "bench_c8_vllm_32k.py")
        m.save(stage / "pv_config.json", cfg)

    live.patch = patched
    live.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all checks")
    main()
