"""Repeat just one captured layer with the exact untimed forced-union check.

Usage: python guard_panel.py RANK LAYER --board N --panel PAIR --export-all
All changes to the launch script are made inside a fresh temporary directory.
The measured single-op program and deployed workers are unaffected.
"""

import ast
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from run import HERE, REPORTS, replace


def probe():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    if len(sys.argv) < 4 or "--panel" not in sys.argv or "--export-all" not in sys.argv:
        raise SystemExit(__doc__)
    if any(tag in sys.argv for tag in ("--profile", "--panel-rounds", "--only-build")):
        raise SystemExit("Guard checks are diagnostic only")
    rank, layer = map(int, sys.argv[1:3])
    assert rank in (0, 1) and 0 <= layer < 48
    raw = (HERE / "live_probe.py").read_text()
    functions = [
        ast.get_source_segment(raw, node)
        for node in ast.parse(raw).body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("_cpu", "_check_fallback")
    ]
    assert len(functions) == 2
    with tempfile.TemporaryDirectory(dir=REPORTS, prefix="pv8-probe-") as patch:
        tmp = Path(patch)
        for p in HERE.glob("*.py"):
            shutil.copyfile(p, tmp / p.name)
        shutil.copytree(HERE / "kernels", tmp / "kernels")
        panel = tmp / "panel.py"
        replace(
            panel,
            "def compare(pred, ref):",
            "\n\n".join(functions) + "\n\n\ndef compare(pred, ref):",
        )
        replace(
            panel,
            "    for rank, layer in cases:",
            f"    cases = [({rank}, {layer})]\n    for rank, layer in cases:",
        )
        replace(
            panel,
            '                assert metric["matched_exact"]',
            """                if metric["flag_diff"]:
                    def forced_call(mode, dst, observe):
                        return shared.attend(packed, scales, ctx, dst, mode, observe=observe)
                    proof = _check_fallback(shared, forced_call, BASELINE, buffers[BASELINE], buffers[n], ref_flags, mask)
                    metric["guard_proof"] = proof
                    assert proof["both_match"]
                    print("PV_MASK_PROOF", rank, layer, ctx, proof, flush=True)
                else:
                    assert metric["matched_exact"]""",
        )
        subprocess.run(
            [sys.executable, "-Bu", str(tmp / "run.py"), *sys.argv[3:]], check=True
        )


if __name__ == "__main__":
    probe()
