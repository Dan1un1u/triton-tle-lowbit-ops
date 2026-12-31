"""Record token-level uniqueness of question partitions without exporting prompts."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct


def verify_panel(root):
    spec=json.loads((root/"panel.json").read_bytes())
    raw=(root/"questions.json").read_bytes()
    assert sha256(raw).hexdigest()==spec["questions"]
    entries=json.loads(raw)
    del raw
    assert len(entries)==len(spec["domains"])*spec["per_task"]==spec["total"]
    counts=Counter()
    keys=set()
    for i,(name,key,ids) in enumerate(entries):
        assert len(ids)==32768
        assert key==sha256(struct.pack("<32768I",*ids)).hexdigest()
        assert name==spec["domains"][i%len(spec["domains"])]
        counts[name]+=1
        keys.add(key)
    assert len(keys)==len(entries)
    return {"start":spec["start"],"count":len(keys),"domains":dict(counts),
            "tokenizer":spec["tokenizer"],"questions":spec["questions"],
            "key":spec["key"],"input_list":sha256("".join(sorted(keys)).encode()).hexdigest()},keys


def overlap(a,b):
    one,x=verify_panel(a)
    two,y=verify_panel(b)
    assert one["tokenizer"]==two["tokenizer"]
    assert one["domains"]==two["domains"]
    assert x.isdisjoint(y)
    return dict(first=one,second=two,common=len(x&y),unique=len(x|y))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("first",type=Path)
    cli.add_argument("second",type=Path)
    args=cli.parse_args()
    print(json.dumps(overlap(args.first,args.second),indent=2))
