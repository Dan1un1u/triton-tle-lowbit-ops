"""Report a same-device 48-item development screen. No performance claims."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from analyse import as_rows, compare_pair, scores
from decompose import aligned, load
from dev_panel import check, ids, BASE
from export import BINARIES
from package_results import check_files, save
from stats import DOMAINS

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def screen(folder):
    assert __debug__
    check()
    check_files(folder)
    index=ids()
    meta=read(folder/"runs.json")
    assert meta["same_physical_device"]
    d=load(folder)
    selected=sorted(d)
    assert len(selected)>=2
    order,task,_=aligned(d,selected)
    assert order==sorted(index) and Counter(task.tolist())==dict.fromkeys(DOMAINS,16)
    for item in meta["runs"].values():
        cfg=item["config"]
        assert cfg["panel"]=="diagnostic" and cfg["pages"] and cfg["indices"]==index
        assert item["vllm"]=="0.20.0" and item["graph"]=="FULL_DECODE_ONLY"
        if cfg["engine"]=="portable":
            assert item["audited_layers"]==48
            expected=BINARIES
            if cfg["arms"]=="T":
                expected=read(HERE/"evidence/interpolation_builds.json")["T"]["binaries"]
            assert item["binaries"]==expected
    assert {v["config"]["dataset"] for v in meta["runs"].values()}=={read(BASE)["manifest"]}
    by={}
    for a in selected:
        assert set(d[a])==set(index)
        rows=[d[a][i] for i in index]
        for i,row in zip(index,rows):
            assert int(row["slot"])==i%4 and int(row["replays"])==127
            if a in "EFUTZ":
                assert row["table"]==("29" if a in "FTU" else "24")
        by[a]=rows
    contrasts={}
    for j,a in enumerate(selected):
        for b in selected[j+1:]:
            r=compare_pair(by[a],by[b])
            r["first_token_changes"]=sum(int(v["first"])==0 for v in as_rows(folder/"forks.csv")
                                          if v["left"]==a and v["right"]==b)
            assert r["matched_pages"]==len(index)
            contrasts[a+b]=r
    return dict(use="development only",count=len(order),
                scores={a:scores(values) for a,values in by.items()},contrasts=contrasts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--archive",type=Path)
    o=parser.parse_args()
    result=screen(o.run)
    for a,s in result["scores"].items():
        print(a,[s["tasks"][k]["correct"] for k in DOMAINS],round(s["macro"]*100,3))
    for key,c in result["contrasts"].items():
        print(key,round(100*c["change"],3),"pp",len(c["losses"]),"lost",len(c["gains"]),"gained")
    if o.archive:
        o.archive.mkdir(parents=True)
        for f in ("runs.json","forks.csv","requests.csv"):
            shutil.copyfile(o.run/f,o.archive/f)
        save(o.archive/"screen.json",result)


if __name__=="__main__":
    main()
