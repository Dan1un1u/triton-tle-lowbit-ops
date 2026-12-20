"""Run the fixed boundary test with the original, narrow and ordered schedules.

Generate a temporary launcher in a separate directory before running on the
shared host. The original repair harness and its measurements are kept intact.
"""

import argparse
import shutil
from pathlib import Path


def one(path, before, after):
    text = path.read_text(encoding="utf8")
    assert text.count(before) == 1, before
    s = text.replace(before, after)
    compile(s, path.name, "exec")
    path.write_bytes(s.encode("utf8"))


def stage(src, out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for k in src.glob("*.py"):
        shutil.copyfile(k, out / k.name)
    for group in ("kernels", "diagnostics/articles", "diagnostics/mixed"):
        paths = src / group
        (out / group).mkdir(parents=True, exist_ok=True)
        for k in paths.iterdir():
            if k.is_file() and (group == "kernels" or k.name in ("plan.json", "cases.csv")):
                shutil.copyfile(k, out / group / k.name)
    worker = out / "repair_device.py"
    one(worker, "    with distribute(s.shared, span, hits):",
        """    from repair_order import ordered
    method = ordered if span in (24, 48) else distribute
    with method(s.shared, span, hits):""")
    script = out / "repair_replay.py"
    one(script, "default=[32, 8, 2, 1]", "default=[32, 1, 24, 48]")
    one(script, "{32, 16, 8, 4, 2, 1}", "{32, 1, 24, 48}")
    one(script, '    for py in ("guard_workers.py", "repair_device.py"):',
        """    from compact_repair import stage as generate
    from run import FROZEN
    src["private_repair.py"] = generate(stage, FROZEN)
    for py in ("guard_workers.py", "repair_device.py", "repair_order.py"):""")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    stage(a.source, a.out)
