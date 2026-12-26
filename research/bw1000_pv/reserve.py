"""Six *unscored* input probes. Never include these in the 384-request stage."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

QUESTIONS = {
    103: "bd8d5c6ff5bc209dc51fe7d59c94f298240794e6fe056f24ade803bd3ad28b34",
    113: "4f7f613cd49dd35d973d427c4e94e365cf2ec39d3041dee9cecaea5b32dddde7",
    126: "9a42ba8c5a270accd4ac4d86cc4a05e07406f4684407a8fc75fc7e1b7046f6fe",
}
SEEDS = (258, 265, 275)
LAYERS = (0, 4, 14, 22, 34, 42, 44, 45)
NAMES = tuple(f"squad{x}" for x in QUESTIONS) + tuple(f"lookup{x}" for x in SEEDS)


def check(data):
    assert set(data) == {f"squad{x}" for x in QUESTIONS}
    for n, digest in QUESTIONS.items():
        p = data["squad" + str(n)]
        assert len(p) == 32768 and hashlib.sha256(struct.pack("<32768I", *p)).hexdigest() == digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent of fresh1/inputs")
    p.add_argument("output", type=Path, help="Private reserve.json outside Git")
    a = p.parse_args()
    if not __debug__ or Path(__file__).resolve().parents[2] in a.output.resolve().parents:
        raise ValueError("Enable checks and use a private location")
    raw = json.loads((a.root / "fresh1/inputs/block01.json").read_bytes())
    tokens = {"squad" + str(k): raw[k - 64]["input"] for k in QUESTIONS}
    check(tokens)
    with a.output.open("x") as f:
        json.dump(tokens, f, separators=(",", ":"))
