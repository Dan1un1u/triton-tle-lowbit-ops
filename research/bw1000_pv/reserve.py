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


# These inputs are outside the 384 scored prompts and the first two
# numeric panels. Lock them before selecting a clipping policy.
CONFIRM = {
    98: "beee92be554cf45d8fbb9d22a67562a254e06cc422faf2e2d5b22e11b90c1d3e",
    107: "0f9bcd1e3ad8588259965f57191615f7a0c7d6d3b000b864b7ac05a54a70b547",
    119: "b58d716029a6c06425f3b0a991f5605591bd6a3c4a44d83db669f6c4fd2f868d",
}
NEW_SEEDS = (254, 262, 271)
CONFIRM_NAMES = tuple(f"squad{x}" for x in CONFIRM) + tuple(f"lookup{x}" for x in NEW_SEEDS)


def check(data, confirmation=False):
    questions = CONFIRM if confirmation else QUESTIONS
    assert set(data) == {f"squad{x}" for x in questions}
    for n, digest in questions.items():
        p = data["squad" + str(n)]
        assert len(p) == 32768 and hashlib.sha256(struct.pack("<32768I", *p)).hexdigest() == digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Parent of fresh1/inputs")
    p.add_argument("output", type=Path, help="Private reserve.json outside Git")
    p.add_argument(
        "--confirmation", action="store_true", help="Produce confirmation.json instead of reserve.json"
    )
    a = p.parse_args()
    if not __debug__ or Path(__file__).resolve().parents[2] in a.output.resolve().parents:
        raise ValueError("Enable checks and use a private location")
    raw = json.loads((a.root / "fresh1/inputs/block01.json").read_bytes())
    tokens = {"squad" + str(k): raw[k - 64]["input"] for k in (CONFIRM if a.confirmation else QUESTIONS)}
    check(tokens, a.confirmation)
    with a.output.open("x") as f:
        json.dump(tokens, f, separators=(",", ":"))
