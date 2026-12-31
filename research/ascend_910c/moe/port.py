"""Move only the experiment overlay between hosts with a matching C8 install.

Never follow arbitrary references from a supplied bundle. Verify sources
against the sealed file/directory names and leave the old installation alone.
Use the cluster's authenticated transfer mechanism separately.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

MODEL="c8-decode-host-compat-v2"
INPUT="w8a8-input"
POINTER="prepare_bound_timing.path"
ATTN="6592cdc84f13fea26a3470692333392fddc04efe224bae0f19ca4cf2f065e71b"
PREFILL=("prefill-fixpipe","swiglu-prefill-tile32")
REPLAY="c8-paged-int8-pv-replay-v11"
BUILD="c8-paged-int8-pv-build-v12"


def check(path):
    if sha256(path.read_bytes()).hexdigest()!=ATTN:
        raise ValueError("expected the integrated Orbit/ZW Attention object")


def package(policy,attention,dest):
    check(attention)
    pv=Path((policy/POINTER).read_text().strip()).resolve(strict=True)
    src=pv.parent.parent.parent
    if (src/MODEL/INPUT/"pv_config.json").resolve()!=pv:
        raise ValueError("wrong Orbit template")
    inputs=src/MODEL
    dest.mkdir(mode=0o700)
    (dest/"policy").mkdir()
    shutil.copytree(policy/"edge",dest/"policy"/"edge")
    shutil.copyfile(policy/"board",dest/"policy"/"board")
    shutil.copyfile(attention,dest/"ref.o")
    for name in PREFILL:
        shutil.copytree(src/name,dest/"template"/name)
    shutil.copytree(pv.parent,dest/"template"/MODEL/INPUT)
    traj=dest/"template"/MODEL/"trajectory"
    traj.mkdir()
    shutil.copyfile(inputs/"trajectory"/"trajectory.json",traj/"trajectory.json")
    aliases={p.name:p.resolve(strict=True).name for p in src.iterdir() if p.is_symlink()}
    (dest/"symlinks.json").write_text(json.dumps(aliases,sort_keys=True))
    for n in ("16384","32768"):
        path=Path((policy/f"b{n}.path").read_text().strip())
        tmp=dest/"anchors"/n
        shutil.copytree(path/BUILD,tmp/BUILD)
        shutil.copytree(path/REPLAY/"input",tmp/REPLAY/"input")
        shutil.copyfile(path/REPLAY/"report.json",tmp/REPLAY/"report.json")


def unpack(bundle,archive,reports,output):
    # The model, image and official C8 job are local prerequisites. Only new
    # private subdirectories may be created within reports.
    if not archive.is_dir() or not reports.is_dir():
        raise ValueError("provide the existing C8 archive and reports directory")
    check(bundle/"ref.o")
    links=json.loads((bundle/"symlinks.json").read_bytes())
    for name,target in links.items():
        if any(v in ("",".","..") or Path(v).name!=v for v in (name,target)):
            raise ValueError("invalid external mapping")
        if not (archive/target).is_dir():
            raise FileNotFoundError(archive/target)
    for folder in ("template","anchors","policy"):
        tree=bundle/folder
        if tree.is_symlink() or any(p.is_symlink() for p in tree.rglob("*")):
            raise ValueError(f"unexpected link under {tree}")
    output.mkdir(mode=0o700)
    p=output/"policy"
    p.mkdir()
    shutil.copytree(bundle/"policy"/"edge",p/"edge")
    shutil.copyfile(bundle/"policy"/"board",p/"board")
    for n in ("16384","32768"):
        baseline=Path(tempfile.mkdtemp(prefix="quant-attention-resume-pv-moe-",dir=reports))
        for name in (REPLAY,BUILD):
            shutil.copytree(bundle/"anchors"/n/name,baseline/name)
        (p/f"b{n}.path").write_text(str(baseline)+"\n")
    private=Path(tempfile.mkdtemp(prefix="quant-attention-resume-moe-template-",dir=reports))
    for name in (*PREFILL,MODEL):
        shutil.copytree(bundle/"template"/name,private/name)
    for name,target in links.items():
        (private/name).symlink_to((archive/target).resolve(strict=True),target_is_directory=True)
    (private/MODEL/"w8a8").mkdir()
    config=private/MODEL/INPUT/"pv_config.json"
    (p/POINTER).write_text(str(config)+"\n")
    return dict(overlay=str(private),template=str(config),policy=str(p),
                attention=str(bundle/"ref.o"),links=len(links))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="op",required=True)
    for action,names in (("pack",("policy","attention","target")),
                         ("install",("bundle","archive","reports","target"))):
        cmd=subs.add_parser(action)
        for name in names:
            cmd.add_argument(name,type=Path)
    a=parser.parse_args()
    if a.op=="pack":
        package(a.policy,a.attention,a.target)
    else:
        print(json.dumps(unpack(a.bundle.resolve(),a.archive.resolve(),a.reports.resolve(),
                                a.target.resolve()),indent=2))
