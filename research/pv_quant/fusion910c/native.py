"""Run route A's pinned native W8A8 driver in an isolated board queue."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import sys

PINS = {
    "short": ("51766b5f599440b828f731e8b03df308ff9aa9dfb058ef942e928c7b3bad693e",
              "ba290e1f3e3997d373459913a4de2dbc59e77aaf854e61a47d44bce8202128a2"),
    "long": ("400bbcc26d83305f509de8b3a4bf437c592e0b373f5c728ec66ac532019a08ca",
             "c87c04cc47e3b0b82e4e8f8197941cf5384ebc53482194acadd04d7cc629d1f6"),
    "lookup": ("5b1e721059119e0654843af252a8d7f6c0548c3d183ef817a1c58bf68ff369cb",
               "31b97f40d0f6961635d6a225a16507f70d1d251bdc747384a0aba4adbca0cc7d")
}
LIVE = "67c4ea6a74be158338f6767a2b40d00155a59ece70b5aa5ef7995dee07764eb6"


def verify(src, kind):
    for f, pin in zip(("native_w8.py", "paired_tasks.py", "live.py"), (*PINS[kind], LIVE)):
        if sha256((src / f).read_bytes()).hexdigest() != pin:
            raise ValueError(f"Unexpected {kind} runner file {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runner", type=Path)
    ap.add_argument("kind", choices=PINS)
    ap.add_argument("target", type=Path)
    args = ap.parse_args()
    src = args.runner / args.kind
    verify(src, args.kind)
    dst = args.target
    dst.mkdir(parents=True, exist_ok=False)
    for name in ("live.py", "paired_tasks.py",
                 dict(short="prepare_short_qa.py", long="prepare_longbench.py",
                      lookup="record_protocol.py")[args.kind]):
        shutil.copyfile(src / name, dst / name)
    code = (src / "native_w8.py").read_text()
    anchor = '        ("flock -w 1600 9",'
    assert code.count(anchor) == 1
    code = code.replace(anchor, '        ("logs/ascend-baselines.lock", f"logs/pv-private-board-{a.board}.lock"),\n'+anchor)
    compile(code, "native_w8.py", "exec")
    (dst / "native_w8.py").write_text(code)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Remove -O")
    main()
