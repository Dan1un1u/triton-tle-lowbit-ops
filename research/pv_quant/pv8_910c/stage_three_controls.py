"""Create the three-slot version of the short-answer *control* harness."""

import argparse
from hashlib import sha256
from pathlib import Path

import stage_short_qa

OLD = "026c6ffd892919f9c05f8d6306bbbaf2512969cddd7207fd1ee11239f0cb823a"
CURRENT = "de05e9a8645cf6699fa7344253dfb2def9678e4228eb01656cc3133d8ab5b914"


def stage(folder):
    # stage() only creates a new directory. Never change the regular adapter.
    scorer = stage_short_qa.stage(folder)
    dst = Path(folder) / "center_runtime.py"
    raw = dst.read_bytes()
    assert sha256(raw).hexdigest() == CURRENT
    field = b"offset = 24 * 1024**2"
    assert raw.count(field) == 1
    old = raw.replace(field, b"offset = (24 if wide else 12) * 1024**2")
    # Match Git e776c75 and the copy used for the two isolated controls.
    assert sha256(old).hexdigest() == OLD
    dst.write_bytes(old)
    return scorer


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print("SCORE", stage(p.parse_args().folder))
