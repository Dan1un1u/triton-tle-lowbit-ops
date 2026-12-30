"""Only certify consumer measurements. Packed messages are formed before timing."""
import argparse
import json
from pathlib import Path
import summary
from ffn_word_distance import certify


def read(job, original):
    path=job/"ffn-distance.json"
    x=json.loads(path.read_bytes())
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    y=json.loads((original/"ffn-step.json").read_bytes())
    assert x["verified"] and x["diagnostic"] and x["stage"]=="M238" and x["consumer_only"]
    assert plan["study"]["verified"] and x["study"]==plan["study"]["source"]
    assert x["contracts"]==plan["overlay"] and x["ref"]==plan["ref"]["source"]
    assert y["stage"]=="M222" and y["verified"]
    assert all(x[k]==y[k] for k in ("index","bus","ref","arithmetic"))
    for k in ("encode","guarded"):
        assert x["binaries"][k]==y["binaries"][k] and x["text"][k]==y["text"][k]
    assert x["proof"]==certify() and x["packet_bytes"]==65536*48*24
    assert x["edge"]["timed_output_exact"] and min(x["edge"]["clipped"])>0
    assert all(not k["spills"] for k in x["binaries"].values())
    assert [t["site"] for t in x["tests"]]==[0,60,120,191]
    for row in x["tests"]:
        s=row["decode_packet"]
        assert row["timed_output_exact"] and s["graph_batch"]==3
        assert list(summary.timing(s))==x["variants"] and x["variants"][0]=="guarded"
        assert all(len(v)==x["rounds"]>=21 for v in s["samples_us"].values())
    result=summary.extract(path)
    result.update({k:x[k] for k in ("stage","consumer_only","proof","edge","packet_bytes","isa","text","arithmetic")})
    for r in x["tests"]:
        result["site_checks"][str(r["site"])]["clipped"]=r["clipped"]
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("job","reference","output"):parser.add_argument(k,type=Path)
    args=parser.parse_args()
    data=read(args.job,args.reference)
    with args.output.open("x") as f:json.dump(data,f,allow_nan=False)
    print({k:round(v["mean_of_medians_us"],2) for k,v in data["timing"]["decode_packet"]["entries"].items()})
