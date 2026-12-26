"""Export ONLY the six consented 64-question blocks, never weights or results.

Run locally with the pinned T150 commit available in this Git object store.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

REF = "5faa5c074ade4ec0cee248952ef0b1055c0e46f0"
PREFIX = "research/pv_quant"


def fetch(file):
    return subprocess.check_output(["git", "show", f"{REF}:{PREFIX}/{file}"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, help="Parent of fresh1/inputs")
    parser.add_argument("destination", type=Path, help="New private tar.gz outside the worktree")
    args = parser.parse_args()
    pairs = json.loads(fetch("stage_pairs.json"))
    hashes = {p["values"]["bf16"]["input_hash"]: p["values"]["bf16"]["domain"] for p in pairs}
    assert len(pairs) == len(hashes) == 384
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        for path, name in (
            ("stage_eval.py", "stage_eval.py"),
            ("stage_qa.py", "stage_qa.py"),
            ("recall.py", "stage_lookup.py"),
        ):
            (base / name).write_bytes(fetch(path))
        sys.path.insert(0, tmp)
        import stage_eval

        for i in range(6):
            stage_eval.prepare(args.inputs, i, base)
            (base / "stage_inputs.json").rename(base / f"shard{i}.json")
        meta = {
            "ref": REF,
            "inputs": hashes,
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in base.iterdir() if p.is_file()
            },
        }
        (base / "source.json").write_text(json.dumps(meta))
        with tarfile.open(args.destination, "x:gz") as out:
            for file in sorted(base.iterdir()):
                if file.is_file():
                    out.add(file, arcname=file.name)
    print(REF, len(hashes), args.destination.stat().st_size)


if __name__ == "__main__":
    main()
