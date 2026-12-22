"""Restartable, fail-closed jobs for same-board calibration and held-out inference."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "protected910c"
REPLAY = "c8-paged-int8-pv-replay-v11"
SETS = {
    "records": ("lookup", "records1/inputs", [54]*4, 2),
    "long": ("long", "lb_public/lb32", [64]*6+[3], 0),
    "squad": ("fresh", "fresh1/inputs", [64]*8, 0),
    "hotpot": ("fresh", "fresh1/inputs", [64]*8, 8),
}


def parts():
    for subset, (kind, _, counts, index) in SETS.items():
        group = []
        total = 0
        batch = 0
        for b,n in enumerate(counts,index):
            if total+n>216:
                yield subset, batch, group
                group = []
                total = 0
                batch += 1
            group.append(f"{kind}:{b}:0:{n}")
            total += n
        yield subset, batch, group


def run(folder, label, cmd, indicator, subdir, check):
    """Write an immutable command log and publish a pointer only after validation."""
    folder.mkdir(mode=0o700, exist_ok=True)
    assert re.fullmatch("[a-zA-Z0-9_-]+",label)
    pointer = folder / (label+".path")
    command = folder / (label+".args")
    line = shlex.join([str(x) for x in cmd])
    if pointer.exists():
        path = Path(pointer.read_text().strip())
        assert command.read_text()==line
        check(path)
        return path
    attempt = 0
    log = folder/(label+".log")
    while log.exists():
        attempt += 1
        log = folder/f"{label}.{attempt}.log"
    with log.open("x") as stream:
        command.write_text(line)
        print("BEGIN", label, log, flush=True)
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=folder,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1"),
                       check=True)
    rows = [s.split()[1] for s in log.read_text().splitlines() if s.startswith(indicator+" ")]
    assert len(rows)==1
    path = (Path(rows[0])/subdir).resolve(strict=True)
    check(path)
    pointer.write_text(str(path)+"\n")
    print("END", label, path, flush=True)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("native","anchors","paired","guard","original"))
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--assets",type=Path,required=True)
    ap.add_argument("--board",type=int,required=True)
    ap.add_argument("--prefix",required=True)
    ap.add_argument("--anchors",default="b")
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--sets",nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--flags",default="")
    args = ap.parse_args()
    folder = args.output.resolve(strict=True)
    root = args.assets.resolve(strict=True)
    board = str(args.board)
    assert args.board in range(8)
    assert re.fullmatch("[a-zA-Z0-9_-]+",args.prefix)
    if args.mode=="native":
        import native
        for subset in args.sets:
            kind,path,counts,index = SETS[subset]
            kind = "short" if kind=="fresh" else kind
            dst = folder / ("driver-"+args.prefix) / kind
            if not dst.exists():
                subprocess.run([sys.executable,HERE/"native.py",root/"native1",kind,dst],check=True)
            native.verify(root/"native1"/kind,kind)
            files = [f"block{i:02}.json" for i in range(index,index+len(counts))]
            def check(p):
                data = json.loads(p.read_bytes())
                assert data["completed"] and data["board"]==args.board
                assert len(data["tasks"])==sum(counts)
                assert all(t['replays']==[127,127] for t in data["tasks"])
            run(folder,args.prefix+"-"+subset,
                [sys.executable,dst/"native_w8.py",root/path/"manifest.json","--board",board,
                 "--only",*files],"PAIRED","native.json",check)
        return
    if args.mode=="anchors":
        for ctx in (32768,16384,24576):
            flags = ["--overlap"] if ctx==16384 else []
            flags += ["--peer-schedule","edges_wide" if ctx==16384 else "edges_narrow"]
            flags += ["--rounds","72","--layer-order","20","--profile"] if args.profile else [
                "--rounds","28","--layer-order","5"]
            def check(p):
                data = json.loads((p/REPLAY/"report.json").read_bytes())
                assert data["completed"] and data["config"]["board"]==args.board
                assert set(data["ranks"])=={"0","1"}
            run(folder,args.prefix+str(ctx),
                [sys.executable,BASE/"run.py","--board",board,"--private","--advance-tiles",
                 "--float-control","--thresholds","orbit","--context",str(ctx),*flags],
                "REPLAY","",check)
        return
    def anchor(ctx):
        return (folder/f"{args.anchors}{ctx}.path").read_text().strip()
    flags = ["--parts-shadow"] if args.mode=="paired" else ["--arms","guard"]
    if args.mode=="original":
        flags += ["--kv","original"]
    for ds,i,specs in parts():
        if ds not in args.sets:
            continue
        def check(p):
            data = json.loads(p.read_bytes())
            assert data["retrieval_completed"] and data["physical_board"]==args.board
            if args.mode=="original":
                assert data["pv"]["fusion"]["calibration"]=="original" and not data["pv"].get("fixed_kv")
            else:
                assert data["kv_after"]==data["kv_install"]
            assert len(data["retrieval"])==sum(int(s.split(":")[-1]) for s in specs)
            for row in data["retrieval"]:
                assert row["guard"]["calls"]==[144,144] and row["guard"]["graph_replays"]==127
                if args.mode=="paired":
                    assert row["tensors"]["count"]==288 and row["frozen"]["graph_replays"]==127
        run(folder,args.prefix+"-"+ds+str(i),[sys.executable,HERE/"study.py",
            "--assets",root,"--board",board,"--tail",anchor(32768),"--mid",anchor(16384),
            *flags,*shlex.split(args.flags),*[z for s in specs for z in ("--part",s)]],
            "PAIRED","c8-result.json",check)


if __name__=="__main__":
    if not __debug__:
        sys.exit("Assertions required")
    main()
