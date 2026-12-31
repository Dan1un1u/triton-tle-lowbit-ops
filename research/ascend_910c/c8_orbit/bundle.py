"""Produce a portable source-only handoff from a checkout with the pinned object."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
from prepare import HERE, PIN, prepare
from zw_schedule import candidate_files


def bundle(output):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepare(root / "src")
        meta = {"snapshot": PIN, "files": {}}
        with tarfile.open(output, "x:gz") as archive:
            for item in (
                "replay.sh",
                "paired.py",
                "orbit_board.py",
                "check_torch.py",
                "summary.py",
                "zw_schedule.py",
                *("candidate/" + k for k in candidate_files(HERE / "candidate")),
            ):
                src = HERE / item
                if not src.is_file() or src.is_symlink():
                    raise ValueError(item)
                data = src.read_bytes().replace(b"\r\n", b"\n")
                target = root / "runner" / item
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                meta["files"][item] = hashlib.sha256(data).hexdigest()
            (root / "manifest.json").write_text(json.dumps(meta, indent=2))
            for name in ("src", "runner", "manifest.json"):
                archive.add(root / name, arcname=name)
    print(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    bundle(cli.parse_args().output)
