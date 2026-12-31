"""Read-only checks for the two source archives and their deployment in a private kit."""
from pathlib import Path, PurePosixPath
from hashlib import sha256
import json
import sys
import tarfile


def digest(body):
    return sha256(body).hexdigest()


def checked(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("incomplete kit: "+path.name)
    return path.read_bytes()


def index(archive):
    files={}
    for item in archive:
        name=PurePosixPath(item.name)
        if (not item.name or name.is_absolute() or ".." in name.parts or
                "\\" in item.name or not (item.isdir() or item.isfile())):
            raise ValueError("unsupported package member")
        if item.isfile():
            if str(name) in files:
                raise ValueError("duplicate package entry")
            files[str(name)]=item
    return files


def verify(root,installed):
    meta=json.loads(checked(root/"kit.json"))
    expected={"owner.sh","observe.sh","owner_check.py","orbit-reproduce.tgz","moe-live.tgz"}
    if meta["mode"] not in ("240","candidate") or set(meta["members"])!=expected:
        raise ValueError("unrecognized kit")
    for name,known in meta["members"].items():
        if digest(checked(root/name))!=known:
            raise ValueError("kit member changed: "+name)
    with tarfile.open(root/"orbit-reproduce.tgz") as f:
        entries=index(f)
        if not {"manifest.json","runner/replay.sh","runner/orbit_board.py"}<=set(entries):
            raise ValueError("Orbit is incomplete")
        ref=json.loads(f.extractfile("manifest.json").read())
        if ref["snapshot"]!="feb8d435b6767079cb2ae6577342a59add662054":
            raise ValueError("unexpected Orbit release")
        for key,known in ref["files"].items():
            if digest(f.extractfile("runner/"+key).read())!=known:
                raise ValueError("Orbit source signature")
    with tarfile.open(root/"moe-live.tgz") as f:
        names=index(f)
        body=f.extractfile("sources.json").read()
        spec=json.loads(body)
        if digest(body)!=meta["manifest"] or meta["commit"]!=spec["commit"]:
            raise ValueError("wrong manifest")
        if set(names)!={"sources.json"}|set(spec["files"]) or any("/" in k for k in names):
            raise ValueError("incomplete deployment")
        if installed:
            live=root/"live"
            if live.is_symlink() or not live.is_dir():
                raise ValueError("use owner.sh init first")
            if set(p.name for p in live.iterdir())!=set(names):
                raise ValueError("extra or missing file in live; rebuild candidate in a fresh kit")
        for name,entry in names.items():
            wanted=meta["manifest"] if name=="sources.json" else spec["files"][name]
            if (digest(f.extractfile(entry).read())!=wanted or
                    (installed and digest(checked(live/name))!=wanted)):
                raise ValueError("code differs: "+name)
    return meta


if __name__=="__main__":
    mode=sys.argv[1:]
    if mode not in (["init"],["installed"]):
        raise SystemExit("owner_check.py init|installed")
    info=verify(Path(__file__).resolve().parent,mode==["installed"])
    print("KIT",info["mode"],info["commit"],info["manifest"])
