#!/usr/bin/env python3
"""Materialize the exact C8 worker overlay used for the frozen SwiGLU A/B."""

import argparse
import hashlib
import json
from pathlib import Path


BUNDLE = Path(__file__).resolve().parent
BASE = BUNDLE.parent / "c8-decode-host-compat-v2" / "w8a8-input"


def stage_overlay(target):
    pins = json.loads((BUNDLE / "evidence/overlay-sha256.json").read_text(encoding="utf-8"))
    content = {}
    for name, expected in pins.items():
        if Path(name).name != name or Path(name).suffix not in (".py", ".sh", ".json", ".txt"):
            raise ValueError(f"Unexpected overlay filename: {name}")
        override = BUNDLE / "overlay" / name
        source = override if override.is_file() else BASE / name
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Overlay SHA-256 mismatch: {source}")
        if source.suffix == ".py":
            compile(data, str(source), "exec")
        content[name] = data

    target.mkdir()
    for name, data in content.items():
        (target / name).write_bytes(data)
    print(f"Prepared {len(content)} verified C8 worker files in {target}")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("target", type=Path)
    stage_overlay(args.parse_args().target)
