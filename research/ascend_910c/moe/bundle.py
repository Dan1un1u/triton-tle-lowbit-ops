"""Package only the 910C MoE overlay, including uncommitted candidate edits."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
START = "54aa487248797be5b281862ea83fb8459fafc0c9"


def member(out, name, data):
    item = tarfile.TarInfo(name)
    item.mode, item.size, item.mtime = 0o600, len(data), 0
    out.addfile(item, io.BytesIO(data))


def files():
    for suffix in ("*.py", "*.sh", "*.cce", "*.h"):
        for path in sorted(HERE.glob(suffix)):
            if path.is_symlink():
                raise ValueError(path)
            yield path.name, path
    # The optional direct sender is built separately. Pin the native sources
    # here so it cannot be injected from a different packet contract.
    for name in ("x4_packet.cce","x4_fused.cce","small_peer.cce"):
        yield name, HERE/"analysis"/name
    yield "memory_sample.py", HERE / "analysis/memory_sample.py"
    yield "orbit_board.py", HERE.parent / "c8_orbit/orbit_board.py"


def pack(dest):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", START, commit], cwd=ROOT, check=True)
    manifest = {"commit": commit, "base": START, "files": {}}
    with tarfile.open(dest, "x:gz") as tar:
        for name, path in files():
            data = path.read_bytes().replace(b"\r\n", b"\n")
            if name.endswith(".py"):
                compile(data, name, "exec")
            member(tar, name, data)
            manifest["files"][name] = sha256(data).hexdigest()
        body = json.dumps(manifest, sort_keys=True, indent=2).encode()
        member(tar, "sources.json", body)
    return sha256(body).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    print(pack(cli.parse_args().bundle))
