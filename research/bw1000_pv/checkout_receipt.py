"""Read-only verification of a clean Linux worktree before using any devices.

Hash raw bytes against tree objects instead of relying on git status alone:
mixed line endings in a few historical text blobs can trigger clean filters.
Use a fresh detached worktree with no other files and `python3 -B`.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess


def check(root, revision):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    root = root.resolve()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    source = git("rev-parse","HEAD").decode().strip()
    assert len(revision) >= 7 and source.startswith(revision)
    assert Path(os.fsdecode(git("rev-parse","--show-toplevel").rstrip())).resolve() == root
    assert git("diff","--cached","--name-only",source,"--") == b""
    names = set()
    size = 0
    digest = hashlib.sha256()
    for entry in git("ls-tree","-rz",source).split(b"\0"):
        if not entry:
            continue
        info, raw = entry.split(b"\t",1)
        mode, typ, oid = info.split()
        item = os.fsdecode(raw)
        path = root/item
        assert typ == b"blob" and mode in (b"100644",b"100755")
        status = path.lstat()
        assert stat.S_ISREG(status.st_mode) and path.resolve() == path
        assert bool(status.st_mode & stat.S_IXUSR) == (mode == b"100755")
        data = path.read_bytes()
        header = f"blob {len(data)}\0".encode()
        assert hashlib.sha1(header + data).hexdigest().encode() == oid, item
        size += len(data)
        names.add(item)
        digest.update(mode + b"\0" + raw + b"\0" + hashlib.sha256(data).digest())
    actual = set()
    for where, folders, files in os.walk(root):
        parent = Path(where)
        for name in folders + files:
            p = parent/name
            if p == root/".git":
                continue
            assert not p.is_symlink()
            if not p.is_dir():
                actual.add(p.relative_to(root).as_posix())
    assert names and actual == names, "Extra or missing files, use a fresh worktree"
    return dict(source=source, tree=git("rev-parse","HEAD^{tree}").decode().strip(),
                files=len(names), bytes=size, raw_sha256=digest.hexdigest(),
                extra_files=len(actual-names), verified=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    print(json.dumps(check(args.root,args.revision),indent=2))
