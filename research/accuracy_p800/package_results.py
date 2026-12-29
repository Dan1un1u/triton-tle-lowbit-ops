"""Build compact, redacted study evidence from existing export directories.

This is an offline step. It never reads private run folders. Destination
folders are created only for complete panels. No overwrites.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

import casebook
import confirm
import decision
import decompose
import lookup_effect
import hotpot_effect
import resolution
import tables
import upstream_cases
from stats import DOMAINS

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def save(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,indent=2,allow_nan=False,ensure_ascii=False)
        f.write("\n")


def retrieval_check(rows,d):
    assert set(rows)==set(d)
    keys={"case","outputs","unique","em","page","ordered","found","response_order"}
    for arm,items in rows.items():
        subset=d[arm]
        assert sorted(r["case"] for r in items)==sorted(i for i,x in subset.items() if x["task"]=="lookup")
        for entry in items:
            assert set(entry)==keys and type(entry["unique"])==type(entry["outputs"])==int
            row=subset[entry["case"]]
            assert entry["page"]==row["page"] and entry["em"]==int(row["correct"])
            assert sum(entry["ordered"])==8*float(row["aux"])
            assert len(entry["ordered"])==len(entry["found"])==8
    return lookup_effect.report(rows)


def check_files(src):
    raw=(src/"runs.json").read_text(encoding="utf8")
    assert not re.search(r"(?:/data/|/root/|/models/|/trial/|[a-zA-Z]:\\|password|token_ids|device_uuid|\b[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}\b)",raw,re.I)
    for file in ("requests.csv","forks.csv"):
        with (src/file).open(encoding="utf8",newline="") as f:
            rows=csv.DictReader(f)
            assert not {"query","prompt","gold","ids","token_ids","uuid","answer","output","device_uuid"}&set(rows.fieldnames)
            for row in rows:
                assert all(x==x.strip() and len(x)<=96 for x in row.values())
                for key in ("input_sha256","output_sha256","page"):
                    if key in row:
                        assert re.fullmatch("[0-9a-f]{64}",row[key])
                if file=="requests.csv":
                    assert row["task"] in DOMAINS


def make(src,slots,dest,support,diagnosis=None):
    fresh=diagnosis is not None
    check_files(src)
    d=decompose.load(src)
    if fresh:
        expect=set("".join(read(HERE/"lock.json")["runs"]))
        n=576
    else:
        expect=set("ABEF")
        n=384
    assert expect<=set(d) and (not fresh or expect==set(d))
    for a in d:
        assert sorted(d[a])==list(range(n)), (a,len(d[a]))
    assert decompose.aligned(d,sorted(d))[0]==list(range(n))
    retrieved=read(slots)
    field_stats=retrieval_check(retrieved,d)
    support_rows=read(support)
    for item in support_rows.values():
        assert set(item)=={"kind","form","halves","chunks","input_sha256"}
        assert item["kind"] in ("comparison","bridge") and item["form"] in ("span","binary")
        assert item["halves"] in ("early","late","split")
        assert len(item["chunks"])==2 and set(item["chunks"])<=set(range(4))
    supports=hotpot_effect.assess(support_rows,d)
    panel=dest/("confirmation" if fresh else "diagnosis")
    panel.mkdir(parents=True)
    for f in ("requests.csv","forks.csv","runs.json"):
        shutil.copyfile(src/f,panel/f)
    shutil.copyfile(slots,panel/"fields.json")
    save(panel/"retrieval.json",field_stats)
    shutil.copyfile(support,panel/"support.json")
    save(panel/"hotpot.json",supports)
    save(panel/"attribution.json",decompose.run(d))
    scores=decision.describe(panel)
    save(panel/"decision.json",scores)
    if not fresh:
        save(panel/"resolution.json",resolution.plan(scores))
        if set("NM")<=set(d):
            sub=json.loads((HERE/"ups.json").read_bytes())
            save(panel/"upstream.json",upstream_cases.summarize(panel,panel,sub))
    else:
        save(panel/"confirm.json",confirm.summarize(diagnosis,panel))
    casebook.generate(panel,panel/"cases")
    filename=dest.parent/("CONFIRMATION.md" if fresh else "DIAGNOSIS.md")
    with filename.open("x",encoding="utf8",newline="\n") as f:
        f.write(tables.render(panel,fresh))
    for path in (panel/"requests.csv",panel/"forks.csv",panel/"runs.json",filename):
        print(path.name,sha256(path.read_bytes()).hexdigest())
    return panel


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("fields",type=Path)
    p.add_argument("destination",type=Path,help="evidence directory within a fresh output location")
    p.add_argument("--support",type=Path,required=True,help="anonymous support positions from hotpot_positions.py")
    p.add_argument("--diagnosis",type=Path,help="previous diagnostic panel for independently locked validation")
    args=p.parse_args()
    make(args.source,args.fields,args.destination,args.support,args.diagnosis)
