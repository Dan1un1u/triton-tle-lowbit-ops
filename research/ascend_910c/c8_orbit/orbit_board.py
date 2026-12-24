"""Bind only a private 910C run to the physical board chosen by the member."""

import os
import subprocess
import sys


def dies(board):
    if type(board) is not int or board not in range(8):
        raise ValueError("Choose a physical board from npu-smi info -m")
    return [2 * board, 2 * board + 1]


def check(board, mapping):
    found = {}
    for row in mapping.splitlines():
        cols = row.split()
        if len(cols) >= 3 and cols[0] == str(board) and cols[1] in ("0", "1"):
            found[int(cols[1])] = int(cols[2])
    if found != dict(enumerate(dies(board))):
        raise ValueError(f"Unexpected 910C board {board} die mapping {found}")


def rewrite(path, substitutions):
    text = path.read_text()
    for a, b in substitutions:
        if text.count(a) != 1:
            raise ValueError(f"Unexpected board binding in {path.name}: {a}")
        text = text.replace(a, b)
    path.write_text(text)


def bind(folder, old, new, *, model):
    """Update locks, both idle checks, visibility and report labels together."""
    before, after = dies(old), dies(new)

    def fields(b, ids):
        visible = ",".join(map(str, ids)) if model else str(ids[0])
        return [
            f"pv-private-board-{b}.lock",
            f"proc-mem -i {b} ",
            f"ASCEND_VISIBLE_DEVICES={visible} ",
        ]

    pairs = list(zip(fields(old, before), fields(new, after)))
    if model:
        rewrite(folder / "run.sh", pairs)
        rewrite(
            folder / "bench_c8_vllm_32k.py",
            [
                (
                    f"physical_devices={before}, physical_board={old},",
                    f"physical_devices={after}, physical_board={new},",
                )
            ],
        )
    else:
        pairs.append(
            (
                f"$1=={old} && $2==0 && $3=={before[0]} ",
                f"$1=={new} && $2==0 && $3=={after[0]} ",
            )
        )
        rewrite(folder / "run-replay.sh", pairs)
        rewrite(
            folder / "bench_c8_paged_int8_pv.py",
            [(f"logical_die={before[0]})", f"logical_die={after[0]})")],
        )


def anchor():
    board = int(os.environ["ORBIT_TEMPLATE_BOARD"])
    dies(board)
    return board


if __name__ == "__main__":
    selected = int(sys.argv[1])
    anchor()
    check(selected, subprocess.check_output(["npu-smi", "info", "-m"], text=True))
    for chip in ("0", "1"):
        s = subprocess.check_output(
            ["npu-smi", "info", "-t", "proc-mem", "-i", str(selected), "-c", chip],
            text=True,
        )
        if "No process in device." not in s:
            raise SystemExit(
                f"Board {selected} die {chip} busy or unavailable. Select another free board."
            )
    print(f"Selected physical board {selected}, logical dies {dies(selected)}")
