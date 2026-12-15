"""Bind local sources to the tested history library."""
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(work):
    files = [work / "w8a8.mu", *sorted(work.glob("*.hpp")), work / "candidate.so"]
    return {p.name: digest(p) for p in files}


def validated_library(work, history, tail):
    report = json.loads((work / "attention.json").read_text())
    if (manifest(work) != report["build"] or report["control"] != digest(history)
            or report["tail"] != digest(tail) or report["elements"] != 33554432
            or not 0 <= report["pytorch_l2"] < 0.01 or not report["graph_ms"]):
        raise ValueError("Stale build or failed Attention validation. Rebuild and replay the tail.")
    return work / "candidate.so"


if __name__ == "__main__":
    work = Path(sys.argv[1])
    (work / "build.json").write_text(json.dumps(manifest(work), indent=2))
