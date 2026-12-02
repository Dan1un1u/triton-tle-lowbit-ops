"""Tie the prefix's handoff slot stride to the launch's active query blocks."""
from hashlib import sha256
from pathlib import Path
import sys


SOURCE = "3af2b318dae864a9e5710139b8f4f7feace4f3fca11e1208eab23d163ce72f51"
CUBE = "    %15 = arith.muli %3, %c32_i32 : i32\n    %16 = arith.addi %15, %6 : i32"
VECTOR = "    %14 = arith.muli %3, %c32_i32 : i32\n    %15 = arith.addi %14, %6 : i32"


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    raw = src.read_bytes()
    assert sha256(raw).hexdigest() == SOURCE
    text = raw.decode()
    for slot in (CUBE, VECTOR):
        assert text.count(slot) == 1
        text = text.replace(slot, slot.replace("%c32_i32", "%arg17"))
    dst.write_bytes(text.encode())
