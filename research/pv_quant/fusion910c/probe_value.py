"""Warm up and compare the BF16 prefill V writer on a private C8 replay board."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

import screen

HERE=Path(__file__).resolve().parent
COPIES={
    "c8_graph_kv.py":"83af519a4818243818d481f50b9c540f208b7607ce8c218d8f7d4da4309aeb89",
    "c8_prefill_source.py":"5a21a9fd66452becd0660914908aa77b2fff6dd01e73684dccad508595b53adf"}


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
    obj=build/"write_values.o"
    h1,h2=[s.split()[0] for s in (build/"value.sha256").read_text().splitlines()]
    assert h1==run.digest(HERE/"write_values.cce") and h2==run.digest(obj)
    shutil.copyfile(obj,target/obj.name)
    for name in ("value_runtime.py","mini_value.py","write_values.cce"):
        shutil.copyfile(HERE/name,target/name)
    run.replace(target/"run-replay.sh","/variant/sweep_device.py","/variant/mini_value.py")
    print("REPLAY",root,flush=True)
    subprocess.run(["bash",str(target/"run-replay.sh"),str(root)],check=True)
    file=target.parent/"report.json"
    data=json.loads(file.read_bytes())
    assert data["completed"] and data["board"]==board
    assert data["digest"]==run.digest(HERE/"value_runtime.py") and data["binary"]==h2
    print(data["median_us"],flush=True)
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
