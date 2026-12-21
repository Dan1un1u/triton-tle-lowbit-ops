"""Prepare the static scale test on previously unused short questions.

Hold the installed tables, C8 worker and all math exactly fixed. Only the input
manifest, scorer, batch size and provenance field differ from fixed lookup.
"""
from hashlib import sha256
from pathlib import Path
import sys

from prepare_short_qa import digest

HERE = Path(__file__).resolve().parent
ADAPTER = "ba290e1f3e3997d373459913a4de2dbc59e77aaf854e61a47d44bce8202128a2"
PARENT = "33216c635fa0e1b6c52c08985bb023a11b95a7176603530317c57e00d0d7dbe1"
INSTALL = "9920f6d8abd4263ff8e7a83f7df7939371ef9af420e417992e74a609f2735ace"


def generate(base=HERE):
    source = base / "lookup_calibration.py"
    assert digest(source) == PARENT
    assert digest(base / "static_calibration.py") == INSTALL
    code = source.read_text(encoding="utf8")
    for old, new in (
        ("Replay retrieval", "Replay new short questions"),
        ('cfg["task_count"] == 54', 'cfg["task_count"] == 64'),
        ("range(2, 6)", "range(16)"),
        ("31b97f40d0f6961635d6a225a16507f70d1d251bdc747384a0aba4adbca0cc7d", ADAPTER),
        ("lookup_driver=", "fresh_driver="),
    ):
        assert code.count(old) == 1
        code = code.replace(old, new)
    compile(code, "fresh_live.py", "exec")
    return code.encode("utf8")


def stage(folder):
    assert digest(folder / "paired_tasks.py") == ADAPTER
    with (folder / "fresh_live.py").open("xb") as f:
        f.write(generate(folder))
    return sha256(generate(folder)).hexdigest()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep validation enabled")
    print("FRESH", stage(Path(sys.argv[1])))
