"""Package a clean 240 rerun or a working candidate, without a second checkout.

Run this on the host containing the Git repository. No server input, model,
credential or execution trace belongs in the transfer archive.
"""
from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

HERE=Path(__file__).resolve().parent
MOE=HERE.parent
ORBIT=MOE.parent/"c8_orbit"
ROOT=MOE.parents[2]
SOURCE="4e0ce7ab57f1ab0f33c1dfb6d17d33c43eb3f2d8ab6e1c1e9ad7d065e8d6a2e1"
TOOLS=("owner.sh","observe.sh","owner_check.py")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def regular(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing non-symlink source: {path.name}")
    return path.read_bytes().replace(b"\r\n",b"\n")


def module():
    spec=importlib.util.spec_from_file_location("pack_moe",MOE/"bundle.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def repo_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9_]+\.(?:py|cce|sh|h)",name):
        raise ValueError("invalid archive source name")
    if name=="orbit_board.py":
        path=ORBIT/name
    elif name in {"memory_sample.py","x4_packet.cce","x4_fused.cce","small_peer.cce"}:
        path=HERE/name
    else:
        path=MOE/name
    return path.relative_to(ROOT).as_posix()


def pinned(dest,overlay):
    manifest=regular(MOE/"evidence/clean240-sources.json")
    if sha(manifest)!=SOURCE:
        raise ValueError("unexpected reference source list")
    info=json.loads(manifest)
    files={repo_name(key):key for key in info["files"]}
    # The private experiment history is not a dependency of this port. Locate the
    # import after a normal or squash merge. Every member is checked below against
    # the original signed-off manifest, never against the current candidate.
    imported=subprocess.check_output(
        ["git","log","-1","--format=%H","--diff-filter=A","HEAD","--",
         "research/ascend_910c/moe/evidence/clean240-sources.json"],
        cwd=ROOT,text=True).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", imported):
        raise ValueError("missing 240 import, fetch full main history")
    proc=subprocess.run(["git","-c","core.autocrlf=false","archive","--format=tar",imported,*files],
                        cwd=ROOT,stdout=subprocess.PIPE,check=True)
    seen=set()
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as git,tarfile.open(dest,"x:gz") as output:
        for member in git:
            if member.isdir():
                continue
            if not member.isreg() or member.name not in files or member.name in seen:
                raise ValueError("unexpected member")
            short=files[member.name]
            data=git.extractfile(member).read().replace(b"\r\n",b"\n")
            if sha(data)!=info["files"][short]:
                raise ValueError("pinned source differs: "+short)
            overlay.member(output,short,data)
            seen.add(member.name)
        if seen!=set(files):
            raise ValueError("incomplete archive")
        overlay.member(output,"sources.json",manifest)
    return sha(manifest)


def assemble(dest,*,candidate=False,orbit=None):
    receipt=ROOT.parent/"receipt.json"
    if receipt.is_file():
        job=json.loads(receipt.read_bytes())
        if (job.get("chip"),job.get("track"))==("ascend_910c","moe") and candidate!=(job["mode"]=="candidate"):
            raise ValueError("The kit must match the staged mode. Use python3 ../run.py pack OUTPUT.")
    overlay=module()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("choose a fresh kit path")
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        if orbit is None:
            orbit=tmp/"orbit-reproduce.tgz"
            subprocess.run([sys.executable,"-B",str(ORBIT/"bundle.py"),str(orbit)],cwd=ROOT,check=True)
        if not orbit.is_file() or orbit.is_symlink():
            raise ValueError("missing Orbit reproduction pack")
        with tarfile.open(orbit) as src:
            root=src.extractfile("manifest.json").read()
            if json.loads(root)["snapshot"]!="feb8d435b6767079cb2ae6577342a59add662054":
                raise ValueError("different Orbit archive")
            for name in ("runner/replay.sh","runner/orbit_board.py","runner/paired.py"):
                if sha(src.extractfile(name).read())!=sha(regular(ORBIT/Path(name).name)):
                    raise ValueError("Orbit runner differs")
        pkg=tmp/"moe-live.tgz"
        name="candidate" if candidate else "240"
        digest=overlay.pack(pkg) if candidate else pinned(pkg,overlay)
        with tarfile.open(pkg) as src:
            body=src.extractfile("sources.json").read()
            if sha(body)!=digest:
                raise ValueError("overlay source signature")
        pieces={f:regular(HERE/f) for f in TOOLS}
        pieces.update({"moe-live.tgz":pkg.read_bytes(),"orbit-reproduce.tgz":orbit.read_bytes()})
        meta=dict(mode=name,commit=json.loads(body)["commit"],manifest=digest,
                  members={k:sha(v) for k,v in pieces.items()})
        with tarfile.open(dest,"x:gz") as f:
            for k,v in pieces.items():
                overlay.member(f,k,v)
            overlay.member(f,"kit.json",(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
        return meta


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--candidate",action="store_true",help="package the working overlay including uncommitted edits")
    p.add_argument("--orbit-pack",type=Path,
                   help="reuse the Orbit reproduction archive from your verified first run (for offline development)")
    args=p.parse_args()
    result=assemble(args.output,candidate=args.candidate,orbit=args.orbit_pack)
    print(result["mode"],result["commit"],result["manifest"])
