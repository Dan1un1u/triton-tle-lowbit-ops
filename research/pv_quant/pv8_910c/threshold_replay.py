"""Generate a seven-path update-to-output replay for two D3 rounding probes.

Start with the five verified binaries, add two independent D3 kernels, and
rotate all seven in the same graph timing. No path is selected from its
measured latency. Original binary and output checks remain in force.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from threshold_variant import one

EXTRA = {
    "key3": "896975dc9d7e02242c3c6dc0ca3bd665ea0f13ae13bcdf1fac228ec49e220f4e",
    "page3": "20d2d06ff451233583158c6cfa16081e1a8dfc295e5f09e1aea5264c33769209",
}
BASE = Path(__file__).resolve().parent


def pins(text):
    marker = "from mixed_depth import plan"
    return one(text, marker, marker + f"\n\nPINS = {{**PINS, **{EXTRA!r}}}")


def host(s):
    s = pins(s)
    s = one(s, '"pv8": a.six}', '"pv8": a.six, "key3": a.key3, "page3": a.page3}')
    s = one(s, '"probe", "panel")', '"probe", "key3", "page3", "panel")')
    return one(s, "choices=range(5, 101, 5), default=20", "choices=(7, 14), default=14")


def kernel(s):
    mark = '            "pv8": Center(self.kv[1], self.scales[1]),'
    extension = "".join(
        f'\n            "{name}": ShortCenter(self.kv[1], self.scales[1]),'
        for name in EXTRA
    )
    s = one(s, mark, mark + extension)
    return one(s, '"pv8", "cann"]', '"pv8", "key3", "page3", "cann"]')


def audit(s):
    s = pins(s)
    s = one(s, ' / "diagnostics" / "boundary"', ' / "diagnostics" / "phase"')
    s = one(s, '"pv8", "cann")', '"pv8", "key3", "page3", "cann")')
    s = one(s, '"pv8", "mixed")', '"pv8", "mixed", "key3", "page3")')
    s = one(s, '("s8", "cann", "probe")', '("s8", "cann", "probe", "three", "mixed")')
    s = one(s, "(48, 20)", "(48, 14)")
    return one(s, "(1, 5)", "(1, 7)")


def stage(path, source=BASE):
    out = Path(path)
    edits = {"boundary.py": host, "boundary_device.py": kernel, "boundary_audit.py": audit}
    changes = {}
    for name, patch in edits.items():
        text = patch((source / name).read_text(encoding="utf8"))
        compile(text, name, "exec")
        changes[name] = text
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for file in source.glob("*.py"):
        if file.name in changes:
            (out / file.name).write_bytes(changes[file.name].encode("utf8"))
        else:
            shutil.copy2(file, out / file.name)
    if (source / "kernels").is_dir():
        shutil.copytree(source / "kernels", out / "kernels")
    for name in ("diagnostics/mixed/plan.json", "diagnostics/articles/cases.csv", "evidence/run.json"):
        if (source / name).is_file():
            (out / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / name, out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
