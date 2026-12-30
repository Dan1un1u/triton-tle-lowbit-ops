"""Review the single-owner diagnostic and verify its data and runtime lineage."""
import argparse
import json
from pathlib import Path

import summary
from ffn_issue_live import TWO_SLOT


def locations(rows,relay):
    # Counters per K64. Each read covers 16 bytes. Thread/wave ownership
    # changes, but logical matrix elements and row scales do not.
    assert rows in (128,64,32)
    seen=set()
    reads=set()
    for tid in range(256):
        t=tid//64
        l=tid%16
        part=(tid//16)%4
        for k in range(4):
            if relay:
                r=tid//4
                col=k*64+r
                q=(tid%4)^((r>>1)&3)
            else:
                col=32*t+4*(l%4)+l//4+(k%2)*16+(k//2)*128
                q=part
            reads.add((col,q))
        for i in range(rows//16):
            for j in range(2):
                for w in range(4):
                    seen.add((l+16*i,32*t+16*j+4*part+w))
    assert len(reads)==1024 and len(seen)==rows*128
    assert all(0<=c<256 and 0<=i<4 for c,i in reads)
    assert all(0<=r<rows and 0<=c<128 for r,c in seen)
    return dict(rows=rows,unique_half_panels=len(reads),writes=len(seen))


def main(job,ref):
    f=job/"ffn-column4.json"
    a=json.loads(f.read_bytes())
    old=json.loads((ref/"ffn-lab.json").read_bytes())
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    assert a["verified"] and a["diagnostic"] and a["stage"]=="M229"
    assert plan["study"]["verified"] and a["study"]==plan["study"]["source"]
    assert a["contracts"]==plan["overlay"] and a["ref"]==plan["ref"]["source"]
    assert all(a[k]==old[k] for k in ("bus","index","ref"))
    assert a["text"]["gate"]==TWO_SLOT
    for k in ("gate","down","encode"):
        assert a["binaries"][k]==old["binaries"]["p_issue"][k]
    result=summary.extract(f)
    result["coverage"]=[locations(r,k) for r in (128,64,32) for k in (True,False)]
    assert [v["site"] for v in a["tests"]]==[0,60,120,191]
    opts=a["ownership"]["limits"]
    for tag,other in (("private","private24"),("flip","flip24")):
        assert opts[tag]["static"]==opts[other]["static"]
        assert opts[other]["lds"]+opts[other]["reserve"]==opts["relay"]["lds"]
    for row in a["tests"]:
        assert row["timed_output_exact"]
        for c in ("gate","from_topk"):
            assert row[c]["graph_batch"]==3 and row[c]["graph_replay_verified"]
            assert set(row[c]["samples_us"])==set(row["checks"])=={"issue",*opts}
        assert all(y["exact"] and y["ok"] and not y["product_diff"] for y in row["checks"].values())
    assert all(not c["static"]["scratch"] for c in opts.values())
    result["ownership"]=a["ownership"]
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("job","reference","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    report=main(args.job,args.reference)
    with args.out.open("x") as f:json.dump(report,f,allow_nan=False)
