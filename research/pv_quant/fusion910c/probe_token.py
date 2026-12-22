"""Warm up and compare the BF16 Decode KV writer on a private C8 replay board."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

import screen

HERE=Path(__file__).resolve().parent
COPIES={
    "c8_graph_kv.py":"83af519a4818243818d481f50b9c540f208b7607ce8c218d8f7d4da4309aeb89",
    "c8_logical_pages.py":"f375eb85c59c7d822db385cdee83c80d93ea816e413d819ce634681301a618f2"}


def launch(board,anchor,source,build):
    run=screen.run
    p=anchor/run.REPLAY
    rec=json.loads((p/"report.json").read_bytes())
    assert rec["completed"] and rec["config"]["board"]==board and rec["config"]["private"]
    root=screen.folder(anchor)
    (root/run.BUILD).symlink_to(anchor/run.BUILD,target_is_directory=True)
    target=root/run.REPLAY/"input"
    shutil.copytree(p/"input",target)
    for name,expected in COPIES.items():
        assert run.digest(source/name)==expected
        shutil.copyfile(source/name,target/name)
    obj=build/"write_token.o"
    h1,h2=[s.split()[0] for s in (build/"token.sha256").read_text().splitlines()]
    assert h1==run.digest(HERE/"write_token.cce") and h2==run.digest(obj)
    shutil.copyfile(obj,target/obj.name)
    for name in ("token_runtime.py","mini_token.py","write_token.cce"):
        shutil.copyfile(HERE/name,target/name)
    run.replace(target/"run-replay.sh","/variant/sweep_device.py","/variant/mini_token.py")
    print("REPLAY",root,flush=True)
    subprocess.run(["bash",str(target/"run-replay.sh"),str(root)],check=True)
    file=target.parent/"report.json"
    data=json.loads(file.read_bytes())
    assert data["completed"] and data["board"]==board
    assert data["digest"]==run.digest(HERE/"token_runtime.py") and data["binary"]==h2
    print({k:r["median_us"] for k,r in data["modes"].items()},flush=True)
    print("RESULT",file,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board",type=int,required=True)
    parser.add_argument("anchor",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("build",type=Path)
    args=parser.parse_args()
    launch(args.board,args.anchor,args.source,args.build)
