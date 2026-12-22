"""Warm up and compare the decode writer on a private C8 replay board."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

import screen

HERE=Path(__file__).resolve().parent
COPIES={
    "c8_graph_kv.py":"83af519a4818243818d481f50b9c540f208b7607ce8c218d8f7d4da4309aeb89",
    "c8_logical_pages.py":"f375eb85c59c7d822db385cdee83c80d93ea816e413d819ce634681301a618f2",
    "decode_qk_rope_by_head_v3.py":"81d967498ab7a02125c5440578c15f8296c3549595cb91882234621dde81e057"}


def launch(board,anchor,source):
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
    for name in ("decode_producer.py","mini_decode.py"):
        shutil.copyfile(HERE/name,target/name)
    run.replace(target/"run-replay.sh","/variant/sweep_device.py","/variant/mini_decode.py")
    print("REPLAY",root,flush=True)
    subprocess.run(["bash",str(target/"run-replay.sh"),str(root)],check=True)
    file=target.parent/"report.json"
    data=json.loads(file.read_bytes())
    assert data["completed"] and data["board"]==board
    assert data["digest"]==run.digest(HERE/"decode_producer.py")
    print(data["median_us"],flush=True)
    print("RESULT",file,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board",type=int,required=True)
    parser.add_argument("anchor",type=Path)
    parser.add_argument("source",type=Path)
    args=parser.parse_args()
    launch(args.board,args.anchor,args.source)
