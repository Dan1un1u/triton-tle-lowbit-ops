#!/usr/bin/env python3
"""Assemble the frozen C8 worker overlay or record the current candidate inputs."""

import argparse
import hashlib
import json
from pathlib import Path


BUNDLE = Path(__file__).resolve().parent
BASE = BUNDLE.parent / "c8-decode-host-compat-v2" / "w8a8-input"
SUFFIXES = (".py", ".sh", ".json", ".txt")
CANDIDATE_MANIFEST = "c8-candidate.json"
C8_OBJECTS = ("c8_fast_fixpipe.o", "c8_fixpipe_band.o", "swiglu_band.o",
              "swiglu_row_scale.o", "tile32-tree.o")


def stage_overlay(target, *, candidate_kernels=None):
    pins = json.loads((BUNDLE / "evidence/overlay-sha256.json").read_text(encoding="utf-8"))
    overlay = BUNDLE / "overlay"
    names = set(pins)
    if candidate_kernels is not None:
        names.update(path.name for folder in (BASE, overlay) for path in folder.iterdir()
                     if path.is_file() and path.suffix in SUFFIXES)
        if CANDIDATE_MANIFEST in names:
            raise ValueError(f"Reserved overlay filename: {CANDIDATE_MANIFEST}")
    content = {}
    for name in sorted(names):
        if Path(name).name != name or Path(name).suffix not in SUFFIXES:
            raise ValueError(f"Unexpected overlay filename: {name}")
        override = overlay / name
        source = override if override.is_file() else BASE / name
        data = source.read_bytes()
        if candidate_kernels is not None or hashlib.sha256(data).hexdigest() != pins[name]:
            data = data.replace(b"\r\n", b"\n")
        if candidate_kernels is None and hashlib.sha256(data).hexdigest() != pins[name]:
            raise ValueError(f"Overlay SHA-256 mismatch: {source}")
        if source.suffix == ".py":
            compile(data, str(source), "exec")
        content[name] = data

    if candidate_kernels is not None:
        binaries = {}
        for name in C8_OBJECTS:
            binary = (candidate_kernels / name).read_bytes()
            if not binary:
                raise ValueError(f"Empty candidate binary: {candidate_kernels / name}")
            binaries[name] = hashlib.sha256(binary).hexdigest()
        manifest = {
            "native_objects": binaries,
            "worker_files": {name: hashlib.sha256(data).hexdigest() for name, data in content.items()},
        }
        content[CANDIDATE_MANIFEST] = (json.dumps(manifest, indent=2) + "\n").encode()
    target.mkdir()
    for name, data in content.items():
        (target / name).write_bytes(data)
    kind = "candidate" if candidate_kernels is not None else "verified"
    print(f"Prepared {len(names)} {kind} C8 worker files in {target}")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("target", type=Path)
    args.add_argument("--candidate-kernels", type=Path)
    options = args.parse_args()
    stage_overlay(options.target, candidate_kernels=options.candidate_kernels)
